import Carbon.HIToolbox
import Foundation
import Synchronization

/// Labels for macOS virtual key codes in the user's keyboard layout.
public enum KeyNames {
  private static let special: [UInt16: String] = [
    49: "Space", 36: "Return", 48: "Tab", 51: "Delete", 53: "Esc", 56: "Shift", 60: "Right Shift", 59: "Control", 62: "Right Control",
    58: "Option", 61: "Right Option", 55: "Command", 54: "Right Command", 57: "Caps Lock", 63: "Fn", 76: "Enter", 117: "Fwd Del",
    123: "←", 124: "→", 125: "↓", 126: "↑", 115: "Home", 119: "End", 116: "Page Up", 121: "Page Down", 71: "Clear",
    122: "F1", 120: "F2", 99: "F3", 118: "F4", 96: "F5", 97: "F6", 98: "F7", 100: "F8", 101: "F9", 109: "F10", 103: "F11", 111: "F12",
    82: "Num 0", 83: "Num 1", 84: "Num 2", 85: "Num 3", 86: "Num 4", 87: "Num 5", 88: "Num 6", 89: "Num 7", 91: "Num 8", 92: "Num 9",
    65: "Num .", 67: "Num *", 69: "Num +", 75: "Num /", 78: "Num −", 81: "Num =",
  ]
  private static let us: [UInt16: String] = [
    0: "A", 1: "S", 2: "D", 3: "F", 4: "H", 5: "G", 6: "Z", 7: "X", 8: "C", 9: "V", 10: "§", 11: "B", 12: "Q", 13: "W", 14: "E", 15: "R", 16: "Y", 17: "T",
    18: "1", 19: "2", 20: "3", 21: "4", 22: "6", 23: "5", 24: "=", 25: "9", 26: "7", 27: "−", 28: "8", 29: "0", 30: "]", 31: "O", 32: "U", 33: "[", 34: "I",
    35: "P", 37: "L", 38: "J", 39: "’", 40: "K", 41: ";", 42: "\\", 43: ",", 44: "/", 45: "N", 46: "M", 47: ".", 50: "`",
  ]
  private static let layout = Mutex<[UInt16: String]>([:])

  /// Reads the current keyboard layout. AppKit only allows this on the main thread, so the menus call it when they appear.
  @MainActor public static func refresh() {
    guard let source = TISCopyCurrentKeyboardLayoutInputSource()?.takeRetainedValue(),
      let raw = TISGetInputSourceProperty(source, kTISPropertyUnicodeKeyLayoutData) else { return }
    let data = Unmanaged<CFData>.fromOpaque(raw).takeUnretainedValue() as Data
    var names: [UInt16: String] = [:]
    data.withUnsafeBytes { b in
      guard let keys = b.baseAddress?.assumingMemoryBound(to: UCKeyboardLayout.self) else { return }
      for code in us.keys {
        var dead: UInt32 = 0, chars = [UniChar](repeating: 0, count: 4), n = 0
        let r = UCKeyTranslate(keys, code, UInt16(kUCKeyActionDisplay), 0, UInt32(LMGetKbdType()), OptionBits(kUCKeyTranslateNoDeadKeysMask), &dead, 4, &n, &chars)
        let s = String(utf16CodeUnits: chars, count: n).trimmingCharacters(in: .whitespacesAndNewlines).uppercased()
        if r == noErr, !s.isEmpty { names[code] = s }
      }
    }
    layout.withLock { $0 = names }
  }

  public static func label(_ code: UInt16) -> String {
    if let s = special[code] { return s }
    return layout.withLock { $0[code] } ?? us[code] ?? "Key \(code)"
  }
}
