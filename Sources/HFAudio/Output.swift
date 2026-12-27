import AVFoundation
import AudioToolbox
import CoreAudio
import Foundation
import HFCore
import simd
import Synchronization

/// The AVAudioEngine graph and the device it plays on: a stereo bed, and 48 spatial sources for headphones, into a limiter. Used by the control thread only.
final class Output: @unchecked Sendable {
  let mixer: Mixer
  let offline: Bool
  /// Set when the system changed the device. The control thread then builds the graph again.
  let interrupted = Atomic<Bool>(false)
  /// Binaural for headphones, plain stereo for loudspeakers.
  private(set) var binaural = false
  private(set) var running = false
  var wake: @Sendable () -> Void = {}

  private var engine = AVAudioEngine()
  private var sources: [AVAudioSourceNode] = []
  private var placed = [SIMD3<Float>](repeating: SIMD3(0, 0, -1), count: Mixer.spatial)
  private var observer: (any NSObjectProtocol)?
  private var listening = false
  private var volume: Float = 1
  private var scratch: AVAudioPCMBuffer?

  init(mixer: Mixer, offline: Bool) {
    self.mixer = mixer
    self.offline = offline
  }

  deinit { observer.map(NotificationCenter.default.removeObserver) }

  /// Builds a fresh graph for the current device and starts it. forceBinaural is for tests.
  func start(forceBinaural: Bool? = nil) throws {
    stop()
    engine = AVAudioEngine()
    let e = engine, m = mixer
    let mono = AVAudioFormat(standardFormatWithSampleRate: Bank.rate, channels: 1)!, stereo = AVAudioFormat(standardFormatWithSampleRate: Bank.rate, channels: 2)!
    var target = stereo
    if offline {
      try e.enableManualRenderingMode(.offline, format: stereo, maximumFrameCount: 4096)
    } else {
      let hardware = e.outputNode.outputFormat(forBus: 0)
      guard hardware.sampleRate > 0, hardware.channelCount > 0 else { throw CocoaError(.featureUnsupported, userInfo: [NSLocalizedDescriptionKey: "there is no output device"]) }
      target = AVAudioFormat(standardFormatWithSampleRate: hardware.sampleRate, channels: min(2, hardware.channelCount)) ?? stereo
    }
    binaural = forceBinaural ?? (offline ? false : Self.playsOnHeadphones())

    mixer.binaural = binaural

    let sum = AVAudioMixerNode()
    let limiter = AVAudioUnitEffect(audioComponentDescription: AudioComponentDescription(
      componentType: kAudioUnitType_Effect, componentSubType: kAudioUnitSubType_PeakLimiter, componentManufacturer: kAudioUnitManufacturer_Apple, componentFlags: 0, componentFlagsMask: 0))
    let bed = AVAudioSourceNode(format: stereo) { _, _, count, out in
      let b = UnsafeMutableAudioBufferListPointer(out), n = min(Int(count), Mixer.most), s = m.pullBed(n)
      guard b.count == 2, let l = b[0].mData, let r = b[1].mData else { return noErr }
      memcpy(l, s.0, n * 4)
      memcpy(r, s.1, n * 4)
      return noErr
    }
    [sum, limiter, bed].forEach(e.attach)
    try e.connectNode(bed, to: sum, format: stereo)
    if binaural {
      let space = AVAudioEnvironmentNode()
      e.attach(space)
      space.distanceAttenuationParameters.rolloffFactor = 0          // the levels are ours
      space.outputType = .headphones
      sources = (0..<Mixer.spatial).map { i in
        AVAudioSourceNode(format: mono) { silent, _, count, out in
          guard let b = UnsafeMutableAudioBufferListPointer(out)[0].mData?.assumingMemoryBound(to: Float.self) else { return noErr }
          let n = min(Int(count), Mixer.most)
          if let s = m.pull(i, n) { memcpy(b, s, n * 4) } else { memset(b, 0, Int(count) * 4); silent.pointee = true }
          return noErr
        }
      }
      for (i, s) in sources.enumerated() {
        e.attach(s)
        try e.connectNode(s, to: space, format: mono)
        s.renderingAlgorithm = .HRTFHQ
        s.position = AVAudio3DPoint(x: placed[i].x, y: placed[i].y, z: placed[i].z)
      }
      try e.connectNode(space, to: sum, format: stereo)
    }
    try e.connectNode(sum, to: limiter, format: stereo)
    try e.connectNode(limiter, to: e.mainMixerNode, format: stereo)
    try e.connectNode(e.mainMixerNode, to: e.outputNode, format: target)
    limiter.withAudioUnit { unit in
      for (name, value) in [(kLimiterParam_AttackTime, 0.004), (kLimiterParam_DecayTime, 0.06)] as [(AudioUnitParameterID, Float)] {
        AudioUnitSetParameter(unit, name, kAudioUnitScope_Global, 0, value, 0)
      }
    }
    setVolume(volume)

    if !offline {
      observer = NotificationCenter.default.addObserver(forName: .AVAudioEngineConfigurationChange, object: e, queue: nil) { [weak self] _ in self?.changed() }
      watchDefaultDevice()
    }
    e.prepare()
    try e.start()
    running = true
  }

  func stop() {
    if let o = observer { NotificationCenter.default.removeObserver(o); observer = nil }
    if running { engine.stop() }
    running = false
    sources = []
  }

  private func changed() {
    interrupted.store(true, ordering: .relaxed)
    wake()
  }

  /// Leaves one decibel for the peaks between samples.
  func setVolume(_ v: Float) {
    volume = v
    engine.mainMixerNode.outputVolume = 0.89 * v
  }

  /// The spatial node glides to a new direction within this many samples, so a voice should start that much later.
  var lag: Int { binaural ? 128 : 0 }

  /// Direction of a voice as the listener hears it: x right, y up, z behind. Call it before the voice starts.
  func place(_ voice: Int, _ d: SIMD3<Float>) {
    if binaural {
      guard simd_length_squared(d - placed[voice]) > 1e-5, voice < sources.count else { return }
      placed[voice] = d
      sources[voice].position = AVAudio3DPoint(x: d.x, y: d.y, z: d.z)
    } else {
      // Equal power. Something right beside the listener stays a little short of hard left or right, and what is behind folds to the front.
      let side = simd_clamp(d.x, -1, 1), a = (1 + 0.9 * (side < 0 ? -1 : 1) * pow(abs(side), 0.8)) * .pi / 4
      mixer.voices[voice].left.value = cos(a)
      mixer.voices[voice].right.value = sin(a)
    }
  }

  /// Renders without a device. The result belongs to the output and is overwritten by the next call.
  func render(_ frames: Int) throws -> AVAudioPCMBuffer {
    if scratch == nil { scratch = AVAudioPCMBuffer(pcmFormat: engine.manualRenderingFormat, frameCapacity: 4096) }
    guard try engine.renderOffline(AVAudioFrameCount(frames), to: scratch!) == .success else { throw CocoaError(.featureUnsupported) }
    return scratch!
  }

  // MARK: The device

  private static func ask<T>(_ object: AudioObjectID, _ selector: AudioObjectPropertySelector, _ scope: AudioObjectPropertyScope, _ initial: T) -> T? {
    var address = AudioObjectPropertyAddress(mSelector: selector, mScope: scope, mElement: kAudioObjectPropertyElementMain)
    var value = initial, size = UInt32(MemoryLayout<T>.size)
    return withUnsafeMutablePointer(to: &value) { AudioObjectGetPropertyData(object, &address, 0, nil, &size, $0) } == noErr ? value : nil
  }

  private static var defaultDevice: AudioDeviceID {
    ask(AudioObjectID(kAudioObjectSystemObject), kAudioHardwarePropertyDefaultOutputDevice, kAudioObjectPropertyScopeGlobal, AudioDeviceID(0)) ?? 0
  }

  /// Asks the default device what is connected to it.
  static func playsOnHeadphones() -> Bool {
    let device = defaultDevice
    guard device != 0 else { return false }
    let name = (ask(device, kAudioObjectPropertyName, kAudioObjectPropertyScopeGlobal, "" as CFString) ?? "" as CFString) as String
    if name.localizedCaseInsensitiveContains("speaker") || name.localizedCaseInsensitiveContains("display") || name.localizedCaseInsensitiveContains("homepod") { return false }
    var address = AudioObjectPropertyAddress(mSelector: kAudioDevicePropertyStreams, mScope: kAudioObjectPropertyScopeOutput, mElement: kAudioObjectPropertyElementMain)
    var size: UInt32 = 0
    guard AudioObjectGetPropertyDataSize(device, &address, 0, nil, &size) == noErr, size > 0 else { return false }
    var streams = [AudioStreamID](repeating: 0, count: Int(size) / MemoryLayout<AudioStreamID>.size)
    guard AudioObjectGetPropertyData(device, &address, 0, nil, &size, &streams) == noErr else { return false }
    let kinds = streams.compactMap { ask($0, kAudioStreamPropertyTerminalType, kAudioObjectPropertyScopeGlobal, UInt32(0)) }
    if kinds.contains(kAudioStreamTerminalTypeHeadphones) || kinds.contains(0x0302) || kinds.contains(0x0402) { return true }     // also the USB codes for headphones and headsets
    if kinds.contains(kAudioStreamTerminalTypeSpeaker) || kinds.contains(0x0301) { return false }
    if ask(device, kAudioDevicePropertyDataSource, kAudioObjectPropertyScopeOutput, UInt32(0)) == 0x6864_706e { return true }     // 'hdpn'
    let transport = ask(device, kAudioDevicePropertyTransportType, kAudioObjectPropertyScopeGlobal, UInt32(0)) ?? 0
    return transport == kAudioDeviceTransportTypeBluetooth || transport == kAudioDeviceTransportTypeBluetoothLE || name.localizedCaseInsensitiveContains("headphone")
  }

  /// The engine follows the default device by itself, but whether it is a pair of headphones is for us to find out.
  private func watchDefaultDevice() {
    guard !listening else { return }
    listening = true
    var address = AudioObjectPropertyAddress(mSelector: kAudioHardwarePropertyDefaultOutputDevice, mScope: kAudioObjectPropertyScopeGlobal, mElement: kAudioObjectPropertyElementMain)
    AudioObjectAddPropertyListenerBlock(AudioObjectID(kAudioObjectSystemObject), &address, DispatchQueue.global(qos: .utility)) { [weak self] _, _ in self?.changed() }
  }
}
