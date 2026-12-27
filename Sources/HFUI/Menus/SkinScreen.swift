import HFCore
import SwiftUI

/// Characters. The game draws the chosen one in the middle of the window, so that part stays free.
struct SkinScreen: View {
  @Environment(AppModel.self) private var model
  @Environment(\.unit) private var u
  @Environment(\.stage) private var stage
  @Environment(\.calm) private var calm

  private var index: Int { model.roster.firstIndex { $0.id == model.settings.skin } ?? 0 }

  private func show(_ i: Int) {
    guard !model.roster.isEmpty else { return }
    let n = model.roster.count, s = model.roster[(i % n + n) % n]
    guard s.id != model.settings.skin else { return }
    model.settings.skin = s.id
    model.play(.change)
  }

  var body: some View {
    let list = model.roster, skin = list.indices.contains(index) ? list[index] : nil
    MenuPage("Characters", "Looks only. Everybody plays the same.", hints: [Hint("←", "→", label: "Browse"), Hint("Return", label: "Choose"), Hint("Esc", label: "Back")]) {
      if let skin {
        HStack(alignment: .top, spacing: 0) {
          about(skin, number: index + 1, of: list.count)
            .frame(width: min(430, stage.width * 0.3) * u, alignment: .leading)
            .animation(calm ? nil : .easeOut(duration: 0.15), value: skin.id)
          Spacer(minLength: 0)
          roster(list)
        }
        .frame(maxHeight: .infinity, alignment: .top)
        .overlay(alignment: .bottom) { arrows }
      } else {
        Words("The characters are still getting dressed.", .body, Theme.mist).padding(.top, 20 * u)
      }
    }
  }

  private func about(_ s: SkinDef, number: Int, of n: Int) -> some View {
    let ink = Ink(linear: s.accent), text = ink.brightness < 0.2 ? ink.mixed(Theme.snow, 0.45) : ink
    return VStack(alignment: .leading, spacing: 0) {
      HStack(spacing: 10 * u) {
        SkateCut().fill(ink.color).frame(width: 30 * u, height: 14 * u)
        Words(String(format: "%02d of %02d", number, n), .caps, Theme.mist)
      }
      Words(s.name, .title, size: 66).leading(0.9).lineLimit(2).minimumScaleFactor(0.6).fixedSize(horizontal: false, vertical: true).padding(.top, 6 * u)
      Words(s.subtitle, .strong, size: 18, text).fixedSize(horizontal: false, vertical: true).padding(.top, 20 * u)
      Hairline().padding(.vertical, 18 * u)
      Words(s.bio, .body, size: 17, Theme.snow, 0.92).lineSpacing(5 * u).fixedSize(horizontal: false, vertical: true)
      MenuButton("done", "Choose", main: true, adjust: { show(index + $0) }) { model.play(.select); model.screen = .mainMenu }.padding(.top, 30 * u)
    }
    .padding(.top, 26 * u)
  }

  private func roster(_ list: [SkinDef]) -> some View {
    VStack(spacing: 4 * u) {
      ForEach(list.indices, id: \.self) { i in
        let s = list[i], chosen = i == index, ink = Ink(linear: s.accent)
        Press("skin-\(s.id)", adjust: { show(index + $0) }, action: { show(i) }) { c in
          HStack(spacing: 12 * u) {
            Words(s.name, .strong, size: 15.5, chosen ? Theme.snow : Theme.mist).lineLimit(1)
            SkateCut().fill(ink.color).frame(width: 26 * u, height: 16 * u)
              .overlay(SkateCut().stroke(Theme.frost.color(0.35), lineWidth: max(1, u)))
          }
          .padding(.horizontal, 14 * u)
          .frame(maxWidth: .infinity, alignment: .trailing)
          .frame(height: 36 * u)
          .background {
            ZStack(alignment: .trailing) {
              Rectangle().fill(chosen ? Theme.frost.color(0.2) : c.focused ? Theme.frost.color(0.12) : .clear)
              if chosen { Theme.red.color.frame(width: 5 * u) }
            }
            .clipShape(RoundedRectangle(cornerRadius: 5 * u, style: .continuous))
          }
          .overlay { if c.focused { RoundedRectangle(cornerRadius: 5 * u, style: .continuous).strokeBorder(Theme.frost.color(0.7), lineWidth: max(1, 1.5 * u)) } }
        }
        .accessibilityLabel(s.name)
      }
    }
    .frame(width: 250 * u)
  }

  /// For the mouse. The keys left and right do the same from everywhere on this screen.
  private var arrows: some View {
    HStack(spacing: 22 * u) {
      arrow("previous", "chevron.left", -1)
      HStack(spacing: 5 * u) {
        ForEach(model.roster.indices, id: \.self) { i in
          SkateCut().fill(i == index ? Theme.red.color : Theme.frost.color(0.4)).frame(width: (i == index ? 22 : 10) * u, height: 6 * u)
        }
      }
      arrow("next", "chevron.right", 1)
    }
    .padding(.horizontal, 16 * u).padding(.vertical, 8 * u)
    .glass(strength: 0.7)
  }

  private func arrow(_ id: String, _ icon: String, _ d: Int) -> some View {
    Press(id, adjust: { show(index + $0) }, action: { show(index + d) }) { c in
      Image(systemName: icon).font(.system(size: 17 * u, weight: .heavy)).foregroundStyle(Theme.snow.color)
        .frame(width: 40 * u, height: 34 * u)
        .background(SkateCut().fill(c.focused ? Theme.red.color : Theme.raised.color(0.9)))
    }
    .accessibilityLabel(d < 0 ? "Previous character" : "Next character")
  }
}
