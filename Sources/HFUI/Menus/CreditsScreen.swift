import AppKit
import HFCore
import SwiftUI

struct CreditsScreen: View {
  @Environment(MenuFocus.self) private var focus
  @Environment(\.unit) private var u
  @ViewState private var sections = CreditText.load()

  var body: some View {
    MenuPage("Credits", hints: [Hint("↑", "↓", label: "Scroll"), Hint("Return", label: "Open link"), Hint("Esc", label: "Back")], maxWidth: 1180) {
      MenuScroll {
        VStack(alignment: .leading, spacing: 0) {
          VStack(alignment: .leading, spacing: 18 * u) {
            Wordmark(size: 74)
            Words("An unofficial, fan-made game. It is not affiliated with, sponsored by or endorsed by Northeastern University. The university’s name and buildings appear because the game is set on its campus. President Aoun appears as a friendly salute and has no part in the game. All other characters and all events are made up, and the winter is exaggerated. Slightly.", .body, size: 17, Theme.snow, 0.94)
              .lineSpacing(5 * u).fixedSize(horizontal: false, vertical: true)
          }
          .padding(28 * u).frame(maxWidth: .infinity, alignment: .leading).glass(strength: 0.7)
          ForEach(sections.indices, id: \.self) { i in section(i) }
        }
        .padding(.vertical, 6 * u).padding(.trailing, 20 * u)
      }
    }
  }

  private func section(_ i: Int) -> some View {
    let s = sections[i]
    return VStack(alignment: .leading, spacing: 0) {
      Words(s.title, .heading).padding(.top, 30 * u).padding(.bottom, 8 * u)
      ForEach(s.lines.indices, id: \.self) { j in
        let l = s.lines[j]
        // Every line takes the focus, so that the arrow keys scroll through the list.
        Press("line-\(i)-\(j)", action: { if let u = l.link { NSWorkspace.shared.open(u) } }) { c in
          HStack(alignment: .firstTextBaseline, spacing: 14 * u) {
            VStack(alignment: .leading, spacing: 3 * u) {
              Words(l.text, .body, size: 15.5, Theme.snow, 0.92).lineSpacing(3 * u).multilineTextAlignment(.leading).fixedSize(horizontal: false, vertical: true)
              if let a = l.address { Words(a, .note, c.focused ? Theme.ice : Theme.mist).lineLimit(1).truncationMode(.middle) }
            }
            Spacer(minLength: 0)
            if l.link != nil { Image(systemName: "arrow.up.right").font(.system(size: 13 * u, weight: .bold)).foregroundStyle((c.focused ? Theme.snow : Theme.haze).color) }
          }
          .padding(.horizontal, 16 * u).padding(.vertical, 9 * u)
          .background { RowGlow(on: c.focused) }
        }
      }
    }
  }
}

/// The credits come from the text file that lists every source, so that none can be forgotten here.
struct CreditText {
  struct Line { var text: String; var link: URL?; var address: String? }
  struct Section { var title: String; var lines: [Line] }

  static func load() -> [Section] {
    // The map notice does not depend on any file: the licence of OpenStreetMap asks for it.
    let map = Section(title: "Map data", lines: [
      Line(text: "© OpenStreetMap contributors. The campus is made from OpenStreetMap data, which is available under the Open Database License 1.0.",
           link: URL(string: "https://www.openstreetmap.org/copyright"), address: "openstreetmap.org/copyright"),
    ])
    let files = [AssetLocator.asset("ui/credits.md"), AssetLocator.root.appending(path: "docs/CREDITS.md"), AssetLocator.root.appending(path: "CREDITS.md")]
    guard let text = files.lazy.compactMap({ try? String(contentsOf: $0, encoding: .utf8) }).first else {
      return [map, Section(title: "Sources", lines: [Line(text: "The complete list of sources and licences is in docs/CREDITS.md of the project.")])]
    }
    return [map] + parse(text)
  }

  static func parse(_ text: String) -> [Section] {
    var out: [Section] = [], now = Section(title: "Sources and data", lines: [])
    func close() { if !now.lines.isEmpty { out.append(now) } }
    var comment = false
    for raw in text.split(separator: "\n") {
      var l = raw.trimmingCharacters(in: .whitespaces)
      if l.hasPrefix("<!--") { comment = !l.contains("-->"); continue }
      if comment { comment = !l.contains("-->"); continue }
      if l.isEmpty || l.hasPrefix("# ") { continue }
      if l.hasPrefix("#") { close(); now = Section(title: l.drop { $0 == "#" }.trimmingCharacters(in: .whitespaces), lines: []); continue }
      if l.hasPrefix("- ") || l.hasPrefix("* ") { l = String(l.dropFirst(2)) }
      // The map has its own section.
      if l.contains("openstreetmap.org/copyright") { continue }
      now.lines.append(line(l))
    }
    close()
    return out
  }

  /// Takes the first web address out of the sentence and shows it below.
  private static func line(_ s: String) -> Line {
    let plain = s.replacingOccurrences(of: "`", with: "").replacingOccurrences(of: "**", with: "")
    guard let r = plain.range(of: #"https://[^\s,)]+"#, options: .regularExpression) else { return Line(text: plain) }
    var a = String(plain[r]); while a.last == "." { a.removeLast() }
    var t = plain.replacingCharacters(in: r, with: "").replacingOccurrences(of: "()", with: "")
    for (x, y) in [("  ", " "), (" ,", ","), (",,", ","), (", (", " ("), (" .", ".")] { t = t.replacingOccurrences(of: x, with: y) }
    t = t.trimmingCharacters(in: CharacterSet(charactersIn: " ,"))
    return Line(text: t, link: URL(string: a), address: a.replacingOccurrences(of: "https://", with: "").replacingOccurrences(of: "www.", with: ""))
  }
}
