// Stand-in for ears: asks the sound classifier that ships with macOS what it hears in each file.
// usage: swiftc -O listen.swift -o listen && ./listen [--top N] [--label name] file ...
// --label prints the confidence of one class only, for example gunshot_gunfire.
// The analysis window is matched to the length of the sound. Short sounds are played three times with uneven gaps.
import AVFoundation
import SoundAnalysis

final class Best: NSObject, SNResultsObserving {
  var top: [String: Double] = [:]
  func request(_: SNRequest, didProduce result: SNResult) {
    guard let r = result as? SNClassificationResult else { return }
    for c in r.classifications.prefix(80) { top[c.identifier] = max(top[c.identifier] ?? 0, c.confidence) }
  }
}

var args = Array(CommandLine.arguments.dropFirst())
var count = 5
if let i = args.firstIndex(of: "--top") { count = Int(args[i + 1])!; args.removeSubrange(i...i + 1) }
var only: String?
if let i = args.firstIndex(of: "--label") { only = args[i + 1]; args.removeSubrange(i...i + 1) }
for path in args {
  do {
    let f = try AVAudioFile(forReading: URL(fileURLWithPath: path))
    let n = Int(f.length), rate = f.processingFormat.sampleRate
    let one = AVAudioPCMBuffer(pcmFormat: f.processingFormat, frameCapacity: AVAudioFrameCount(n))!
    try f.read(into: one)
    let mono = AVAudioFormat(standardFormatWithSampleRate: rate, channels: 1)!
    let starts = n > Int(rate * 1.5) ? [0] : [0.3, 1.45 + Double(n) / rate, 2.15 + 2 * Double(n) / rate].map { Int($0 * rate) }
    let b = AVAudioPCMBuffer(pcmFormat: mono, frameCapacity: AVAudioFrameCount(starts.last! + n + Int(rate * 1.2)))!
    b.frameLength = b.frameCapacity
    let o = b.floatChannelData![0]
    for i in 0..<Int(b.frameLength) { o[i] = 0 }
    for start in starts {
      for c in 0..<Int(f.processingFormat.channelCount) {
        let s = one.floatChannelData![c]
        for i in 0..<n { o[start + i] += s[i] / Float(f.processingFormat.channelCount) }
      }
    }
    let a = SNAudioStreamAnalyzer(format: mono)
    let q = try SNClassifySoundRequest(classifierIdentifier: .version1)
    q.overlapFactor = 0.8
    q.windowDuration = CMTime(seconds: min(max(Double(n) / rate + 0.1, 0.5), 3), preferredTimescale: 48000)
    let best = Best()
    try a.add(q, withObserver: best)
    a.analyze(b, atAudioFramePosition: 0)
    a.completeAnalysis()
    if let only { print(String(format: "%.2f", best.top[only] ?? 0), URL(fileURLWithPath: path).deletingPathExtension().lastPathComponent); continue }
    let t = best.top.sorted { $0.value > $1.value }.prefix(count).map { String(format: "%@ %.2f", $0.key, $0.value) }
    print(URL(fileURLWithPath: path).deletingPathExtension().lastPathComponent, "->", t.joined(separator: ", "))
  } catch { print(path, "error", error) }
}
