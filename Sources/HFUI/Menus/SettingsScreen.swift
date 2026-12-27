import HFCore
import SwiftUI

enum SettingsTab: Int, CaseIterable {
  case graphics, controls, sound, display
  var title: String { ["Graphics", "Controls", "Sound", "Display"][rawValue] }
}

struct SettingsScreen: View {
  @Environment(AppModel.self) private var model
  @Environment(MenuFocus.self) private var focus
  @Environment(MenuFlow.self) private var flow
  @Environment(\.unit) private var u
  @Environment(\.stage) private var stage

  private func show(_ i: Int) {
    let n = SettingsTab.allCases.count
    guard let t = SettingsTab(rawValue: (i % n + n) % n), t != flow.tab else { return }
    flow.tab = t
    focus.focus("tab-\(t.rawValue)")
    model.play(.select)
  }

  var body: some View {
    MenuPage("Settings", hints: [Hint("↑", "↓", label: "Choose"), Hint("←", "→", label: "Change"), Hint("Q", "E", label: "Section"), Hint("Esc", label: "Back")], maxWidth: 1360) {
      VStack(spacing: 0) {
        MenuScroll(hugs: true) {
          VStack(spacing: 2 * u) {
            switch flow.tab {
            case .graphics: GraphicsRows()
            case .controls: ControlRows()
            case .sound: SoundRows()
            case .display: DisplayRows()
            }
          }
          .padding(.vertical, 10 * u)
        }
        .id(flow.tab)
        .padding(.leading, 10 * u).padding(.trailing, 22 * u).padding(.vertical, 6 * u)
      }
      .glass()
    } trailing: {
      HStack(spacing: 8 * u) {
        KeyCap("Q", size: 12)
        ForEach(SettingsTab.allCases, id: \.self) { t in tab(t) }
        KeyCap("E", size: 12)
      }
    }
    .onAppear {
      focus.extraKeys["settings"] = { code in
        guard code == 12 || code == 14 else { return false }
        show(flow.tab.rawValue + (code == 14 ? 1 : -1))
        return true
      }
      focus.focus("tab-\(flow.tab.rawValue)")
    }
    .onDisappear { focus.extraKeys["settings"] = nil }
  }

  private func tab(_ t: SettingsTab) -> some View {
    let on = flow.tab == t
    return Press("tab-\(t.rawValue)", action: { show(t.rawValue) }) { s in
      Words(t.title, .heading, size: 21, Theme.snow, on || s.focused ? 1 : 0.72).lineLimit(1).fixedSize()
        .padding(.horizontal, 24 * u).frame(height: 42 * u)
        .background {
          SkateCut().fill(on ? Theme.red.color : Theme.raised.color(s.focused ? 0.9 : 0.5))
          if s.focused { SkateCut().stroke(Theme.snow.color(0.9), lineWidth: max(1.5, 2 * u)) }
        }
    }
    .accessibilityLabel(t.title).accessibilityAddTraits(on ? .isSelected : [])
  }
}

// MARK: Graphics

/// Sets of graphics settings that belong together.
enum GraphicsPreset: Int, CaseIterable, Hashable {
  case fast, balanced, beautiful, custom
  var title: String { ["Fast", "Balanced", "Beautiful", "Custom"][rawValue] }
  var note: String {
    ["The least work for the Mac. Only shadows are ray traced.", "Ray-traced light and reflections at 120 pictures per second.",
     "Sharper, and you see farther, at 60 pictures per second.", "Your own mix of the settings below."][rawValue]
  }

  func applied(to g: GraphicsSettings) -> GraphicsSettings {
    var g = g
    switch self {
    case .fast: (g.upscaler, g.upscaleFactor, g.dynamicResolution, g.rtShadows, g.rtGlobalIllumination, g.rtReflections, g.volumetrics, g.viewDistance, g.targetFPS) = (.temporal, 2.5, true, true, false, false, false, 0.8, 120)
    case .balanced: (g.upscaler, g.upscaleFactor, g.dynamicResolution, g.rtShadows, g.rtGlobalIllumination, g.rtReflections, g.volumetrics, g.viewDistance, g.targetFPS) = (.temporal, 2, true, true, true, true, true, 1, 120)
    case .beautiful: (g.upscaler, g.upscaleFactor, g.dynamicResolution, g.rtShadows, g.rtGlobalIllumination, g.rtReflections, g.volumetrics, g.viewDistance, g.targetFPS) = (.temporal, 1.5, true, true, true, true, true, 1.3, 60)
    case .custom: break
    }
    return g
  }

  static func of(_ g: GraphicsSettings) -> GraphicsPreset { [.fast, .balanced, .beautiful].first { $0.applied(to: g) == g } ?? .custom }
}

private struct GraphicsRows: View {
  @Environment(AppModel.self) private var model

  var body: some View {
    @Bindable var m = model
    let g = model.settings.graphics, native = g.upscaler == .native
    let preset = GraphicsPreset.of(g), presets = GraphicsPreset.allCases.filter { $0 != .custom || preset == .custom }
    OptionRow("preset", "Quality", preset.note, presets.map { ($0, $0.title) }, Binding(get: { preset }, set: { model.settings.graphics = $0.applied(to: g) }))
    GroupTitle("Picture")
    OptionRow("upscaler", "Upscaling", upscalerNote(g.upscaler), [(UpscalerMode.temporal, "MetalFX"), (.native, "Off")], $m.settings.graphics.upscaler)
    SliderRow("scale", "Render resolution", native ? "Every pixel is rendered while upscaling is off." : "Lower is faster. Upscaling fills in the rest.",
              Binding(get: { native ? 100 : 100 / g.upscaleFactor }, set: { model.settings.graphics.upscaleFactor = 100 / $0 }), 35...100, step: 5, enabled: !native) { "\(Int($0.rounded())) %" }
    ToggleRow("dynamic", "Adapt the resolution", "Renders fewer pixels for a moment when a scene gets heavy.", $m.settings.graphics.dynamicResolution, enabled: !native)
    OptionRow("fps", "Frame rate", "120 needs a ProMotion display.", [(60, "60"), (120, "120")], $m.settings.graphics.targetFPS, width: 240)
    ToggleRow("between", "Fill in frames", "Draws a picture between every two frames when the GPU can't keep up. Smoother, with a little more delay.", $m.settings.graphics.frameInterpolation)
    SliderRow("fov", "Field of view", "Higher shows more to the sides and makes everything smaller.", $m.settings.graphics.fieldOfView, 60...95, step: 1) { "\(Int($0))°" }
    SliderRow("distance", "View distance", "How far away small things are still drawn.", $m.settings.graphics.viewDistance.percent, 50...150, step: 10) { "\(Int($0)) %" }
    GroupTitle("Ray tracing")
    ToggleRow("shadows", "Shadows", "Soft where they are far from what casts them.", $m.settings.graphics.rtShadows)
    ToggleRow("light", "Indirect light", "Light that bounces off floors, walls and snow. Rooms look best with it.", $m.settings.graphics.rtGlobalIllumination)
    ToggleRow("reflections", "Reflections", "Windows, wet asphalt and ice.", $m.settings.graphics.rtReflections)
    GroupTitle("Atmosphere")
    ToggleRow("fog", "Haze and light beams", nil, $m.settings.graphics.volumetrics)
    ToggleRow("hdr", "HDR", "Brighter highlights on displays that can show them.", $m.settings.graphics.hdr)
    ToggleRow("blur", "Motion blur", nil, $m.settings.graphics.motionBlur)
    ToggleRow("full", "Start in full screen", "Switch any time with Control, Command and F.", $m.settings.startFullScreen)
  }

  private func upscalerNote(_ m: UpscalerMode) -> String {
    switch m {
    case .temporal: "Builds a sharp picture from several smaller ones. Fast."
    case .native: "Sharp and slow."
    }
  }
}

extension Binding where Value == Float {
  /// A factor shown in percent.
  var percent: Binding<Float> { Binding(get: { (wrappedValue * 100).rounded() }, set: { wrappedValue = $0 / 100 }) }
}

// MARK: Controls

private struct ControlRows: View {
  @Environment(AppModel.self) private var model
  @Environment(MenuFlow.self) private var flow
  @Environment(\.unit) private var u
  /// What the last change of a key did to the others.
  @ViewState private var message: String?

  var body: some View {
    @Bindable var m = model
    SliderRow("mouse", "Mouse speed", nil, $m.settings.mouseSensitivity.percent, 10...300, step: 5) { "\(Int($0)) %" }
    SliderRow("aim", "Speed while aiming", "Compared to the normal speed.", $m.settings.aimSensitivity.percent, 10...150, step: 5) { "\(Int($0)) %" }
    ToggleRow("invert", "Invert up and down", nil, $m.settings.invertY)
    ToggleRow("aimtoggle", "Aim with a click", "Off: aim for as long as the right button is held.", $m.settings.toggleAim)
    ToggleRow("crouchtoggle", "Crouch with a tap", "Off: crouch for as long as the key is held.", $m.settings.toggleCrouch)
    GroupTitle("Mouse")
    HStack(spacing: 28 * u) {
      fixed("Left button", "Fire"); fixed("Right button", "Aim"); fixed("Wheel", "Change item"); Spacer(minLength: 0)
    }
    .padding(.horizontal, 22 * u).padding(.vertical, 8 * u)
    let clash = model.settings.conflicts
    if let message { banner(message, Theme.ice) } else if !clash.isEmpty { banner("Some actions share a key. Give each of the marked ones its own.", Theme.amber) }
    HStack(alignment: .top, spacing: 20 * u) {
      VStack(spacing: 2 * u) { group(0, clash); group(1, clash) }
      VStack(spacing: 2 * u) { group(2, clash); group(3, clash) }
    }
    MenuButton("reset", "Reset all keys") {
      model.play(.select)
      flow.question = Question(title: "Reset all keys?", text: "Every action gets the key it had in the beginning.", yes: "Reset", no: "Keep mine", yesFirst: false) {
        model.settings.bindings = GameAction.defaults
      }
    }
    .padding(.top, 22 * u).padding(.bottom, 10 * u)
  }

  private func fixed(_ key: String, _ text: String) -> some View {
    HStack(spacing: 9 * u) { KeyCap(key, size: 12); Words(text, .body, size: 15, Theme.mist) }.fixedSize()
  }

  private func banner(_ text: String, _ ink: Ink) -> some View {
    HStack(spacing: 12 * u) { SkateCut().fill(ink.color).frame(width: 14 * u, height: 18 * u); Words(text, .strong, size: 15); Spacer(minLength: 0) }
      .padding(.horizontal, 22 * u).padding(.top, 12 * u)
  }

  @ViewBuilder private func group(_ i: Int, _ clash: Set<GameAction>) -> some View {
    GroupTitle(ActionGroup.all[i].title)
    ForEach(ActionGroup.all[i].actions, id: \.self) { a in KeyRow(action: a, clash: clash.contains(a)) { message = $0 } }
  }
}

/// An action and its key. Return or a click waits for the new key.
private struct KeyRow: View {
  @Environment(AppModel.self) private var model
  @Environment(MenuFocus.self) private var focus
  @Environment(\.unit) private var u
  let action: GameAction
  let clash: Bool
  let tell: (String?) -> Void
  @ViewState private var waiting = false

  var body: some View {
    let key = model.settings.bindings[action]
    Press("key-\(action.rawValue)", action: listen) { s in
      HStack(spacing: 10 * u) {
        Words(action.title, .body).lineLimit(1).minimumScaleFactor(0.8)
        Spacer(minLength: 8 * u)
        if clash { Image(systemName: "exclamationmark.triangle.fill").font(.system(size: 14 * u)).foregroundStyle(Theme.amber.color) }
        if waiting { Words("Press a key", .strong, size: 14.5, Theme.redBright) }
        else { KeyCap(key.map(KeyNames.label) ?? "None", size: 14, ink: clash ? Theme.amber : Theme.snow) }
      }
      .padding(.leading, 22 * u).padding(.trailing, 16 * u).frame(height: 44 * u)
      .background { RowGlow(on: s.focused || waiting) }
      .overlay { if waiting { RoundedRectangle(cornerRadius: 5 * u, style: .continuous).strokeBorder(Theme.redBright.color, lineWidth: max(1.5, 2 * u)) } }
    }
    .accessibilityLabel(action.title).accessibilityValue(key.map(KeyNames.label) ?? "None")
    .onDisappear { if waiting { focus.capture = nil } }
  }

  private func listen() {
    guard focus.capture == nil else { return }
    model.play(.select)
    waiting = true
    tell(nil)
    focus.capture = { code in
      guard let code else { waiting = false; focus.capture = nil; model.play(.back); return }
      guard !GameSettings.unusableKeys.contains(code) else { model.play(.refuse); tell("\(KeyNames.label(code)) cannot be used. Try another key."); return }
      waiting = false
      focus.capture = nil
      let old = model.settings.bindings[action], moved = model.settings.bind(action, to: code)
      if let o = moved.first, let old { tell("\(KeyNames.label(code)) was taken. \(o.title) now has \(KeyNames.label(old)).") }
      model.play(.start)
    }
  }
}

// MARK: Sound

private struct SoundRows: View {
  @Environment(AppModel.self) private var model
  var body: some View {
    @Bindable var m = model
    let percent: (Float) -> String = { $0 == 0 ? "Off" : "\(Int($0)) %" }
    SliderRow("master", "Overall volume", nil, $m.settings.masterVolume.percent, 0...100, step: 5, text: percent)
    SliderRow("music", "Music", "In the menus and at the end of a match.", $m.settings.musicVolume.percent, 0...100, step: 5, text: percent)
    SliderRow("effects", "Effects", "Steps, doors, weapons and the storm. Headphones tell you where they come from.", $m.settings.effectsVolume.percent, 0...100, step: 5, text: percent)
  }
}

// MARK: Display during play

private struct DisplayRows: View {
  @Environment(AppModel.self) private var model
  @Environment(\.unit) private var u
  var body: some View {
    @Bindable var m = model
    SliderRow("hud", "Size of the display", "Health, items, map and messages during play.", $m.settings.hudScale.percent, 70...140, step: 5) { "\(Int($0)) %" }
    OptionRow("crosshair", "Crosshair", "Pick the one that you see best on snow.", CrosshairTint.allCases.map { ($0, $0.title) }, $m.settings.crosshair, width: 440)
    CrosshairSample(ink: model.settings.crosshair.ink)
    ToggleRow("damage", "Damage numbers", "Shows what each of your hits took off.", $m.settings.damageNumbers)
    ToggleRow("rotate", "Turn the small map", "On: the way you look is always up. Off: north is always up.", $m.settings.rotateMinimap)
    ToggleRow("stats", "Performance readout", "Frame rate and render times in the corner.", $m.settings.showStats)
    ToggleRow("calm", "Less motion", "Menus fade instead of sliding, and banners stay in place.", $m.settings.reduceMotion)
  }
}

/// The crosshair on snow, on brick and at night.
private struct CrosshairSample: View {
  @Environment(\.unit) private var u
  let ink: Ink
  var body: some View {
    HStack(spacing: 0) {
      ForEach([Ink(0xEEF3F8), Ink(0x8C4A3A), Ink(0x17202E)].indices, id: \.self) { i in
        let ground = [Ink(0xEEF3F8), Ink(0x8C4A3A), Ink(0x17202E)][i]
        ground.color.overlay {
          Canvas { c, s in
            let m = CGPoint(x: s.width / 2, y: s.height / 2), a = 9 * u, b = 19 * u, w = 2.4 * u
            var p = Path()
            for (dx, dy) in [(1.0, 0.0), (-1, 0), (0, 1), (0, -1)] { p.move(to: CGPoint(x: m.x + dx * a, y: m.y + dy * a)); p.addLine(to: CGPoint(x: m.x + dx * b, y: m.y + dy * b)) }
            c.stroke(p, with: .color(Theme.night.color(0.75)), style: StrokeStyle(lineWidth: w + 2 * u, lineCap: .round))
            c.stroke(p, with: .color(ink.color), style: StrokeStyle(lineWidth: w, lineCap: .round))
            c.fill(Path(ellipseIn: CGRect(x: m.x - w * 0.7, y: m.y - w * 0.7, width: w * 1.4, height: w * 1.4)), with: .color(ink.color))
          }
        }
      }
    }
    .frame(width: 440 * u, height: 64 * u)
    .clipShape(RoundedRectangle(cornerRadius: 6 * u, style: .continuous))
    .overlay(RoundedRectangle(cornerRadius: 6 * u, style: .continuous).strokeBorder(Theme.frost.color(0.2), lineWidth: max(1, u)))
    .frame(maxWidth: .infinity, alignment: .trailing).padding(.trailing, 20 * u).padding(.bottom, 8 * u)
  }
}
