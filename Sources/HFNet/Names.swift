import Foundation

/// Names come from other machines, so they are data, not text that can be shown as it is.
public enum PlayerName {
  public static let maxCharacters = 20
  static let maxBytes = 48

  /// One line of visible text: no control, formatting or direction characters, no towers of accents, limited length.
  public static func clean(_ raw: String, fallback: String = "Husky") -> String {
    var out = "", marks = 0
    for u in raw.precomposedStringWithCanonicalMapping.unicodeScalars.prefix(256) {
      switch u.properties.generalCategory {
      case .control, .lineSeparator, .paragraphSeparator, .spaceSeparator:
        if !out.isEmpty, out.last != " " { out.append(" ") }
        marks = 0
      case .format, .surrogate, .privateUse, .unassigned: continue
      case .nonspacingMark, .enclosingMark, .spacingMark:
        marks += 1
        if marks <= 2, !out.isEmpty { out.unicodeScalars.append(u) }
      default:
        out.unicodeScalars.append(u)
        marks = 0
      }
    }
    out = String(out.prefix(maxCharacters))
    while out.utf8.count > maxBytes { out.removeLast() }
    out = out.trimmingCharacters(in: .whitespaces)
    return out.isEmpty ? fallback : out
  }

  /// Adds a number if the name is taken.
  static func unique(_ name: String, among taken: [String]) -> String {
    guard taken.contains(name) else { return name }
    for i in 2... {
      let suffix = " \(i)"
      var stem = String(name.prefix(maxCharacters - suffix.count))
      while stem.utf8.count + suffix.utf8.count > maxBytes { stem.removeLast() }
      if !taken.contains(stem + suffix) { return stem + suffix }
    }
    return name
  }

  /// Skins and similar identifiers become parts of file names.
  static func identifier(_ raw: String, fallback: String) -> String {
    let ok = !raw.isEmpty && raw.utf8.count <= 32 && raw.utf8.allSatisfy { ($0 >= 97 && $0 <= 122) || ($0 >= 65 && $0 <= 90) || ($0 >= 48 && $0 <= 57) || $0 == 95 || $0 == 45 }
    return ok ? raw : fallback
  }
}
