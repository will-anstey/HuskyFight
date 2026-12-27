import Foundation
import os

public let log = Logger(subsystem: "edu.huskyfight.game", category: "engine")

/// Finds the Assets and Shaders folders in the app bundle, or in the source tree during development.
public enum AssetLocator {
  public static let root: URL = {
    let fm = FileManager.default
    if let p = ProcessInfo.processInfo.environment["HF_ROOT"] { return URL(fileURLWithPath: p) }
    if let r = Bundle.main.resourceURL, fm.fileExists(atPath: r.appending(path: "Assets").path) { return r }
    var d = URL(fileURLWithPath: CommandLine.arguments[0]).resolvingSymlinksInPath().deletingLastPathComponent()
    while d.path != "/" {
      if fm.fileExists(atPath: d.appending(path: "Package.swift").path) { return d }
      d.deleteLastPathComponent()
    }
    return URL(fileURLWithPath: fm.currentDirectoryPath)
  }()

  public static func asset(_ path: String) -> URL { root.appending(path: "Assets").appending(path: path) }
  public static func shader(_ name: String) -> URL { root.appending(path: "Shaders").appending(path: name) }
  public static func exists(_ path: String) -> Bool { FileManager.default.fileExists(atPath: asset(path).path) }

  /// Per-user folder for settings, caches and captures. Tests set HF_SUPPORT, so that they leave the player's own settings alone.
  public static let support: URL = {
    let own = ProcessInfo.processInfo.environment["HF_SUPPORT"].map { URL(fileURLWithPath: $0) }
    let u = own ?? URL.applicationSupportDirectory.appending(path: "HuskyFight")
    try? FileManager.default.createDirectory(at: u, withIntermediateDirectories: true)
    return u
  }()
}
