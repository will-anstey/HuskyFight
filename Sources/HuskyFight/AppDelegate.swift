import AppKit
import HFCore
import HFUI
import Observation
import SwiftUI

@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate, NSWindowDelegate {
  private var window: NSWindow!
  private var gameView: GameView!
  private var loop: GameLoop?
  private var automation: AutomationServer?
  private let pointer = PointerLock()
  let model = AppModel()

  func applicationDidFinishLaunching(_: Notification) {
    let args = CommandLine.arguments
    let automated = args.contains("--automation")
    buildMenu()
    buildWindow(quiet: automated)
    do {
      let loop = try GameLoop(layer: gameView.metalLayer, input: gameView.input, settings: model.settings) { [model] body in
        DispatchQueue.main.async { MainActor.assumeIsolated { body(model) } }
      }
      self.loop = loop
      model.settingsChanged = { [weak loop] s in guard let loop else { return }; loop.perform { loop.apply(s) } }
      model.command = { [weak self] in self?.handle($0) }
      if let i = args.firstIndex(of: "--automation"), i + 1 < args.count {
        automation = AutomationServer(path: args[i + 1], loop: loop, input: gameView.input, model: model)
      }
      loop.start()
      watchScreen()
      if model.settings.startFullScreen, !automated { window.toggleFullScreen(nil) }
    } catch {
      let alert = NSAlert(error: error)
      alert.messageText = "HuskyFight could not start"
      alert.runModal()
      NSApp.terminate(nil)
    }
  }

  /// - Parameter quiet: a test copy shows its window, but leaves keyboard and pointer to whoever is working on this Mac.
  private func buildWindow(quiet: Bool) {
    let screen = NSScreen.main?.visibleFrame ?? NSRect(x: 0, y: 0, width: 1440, height: 900)
    let size = NSSize(width: min(1440, screen.width), height: min(900, screen.height))
    window = NSWindow(contentRect: NSRect(origin: .zero, size: size),
                      styleMask: [.titled, .closable, .miniaturizable, .resizable, .fullSizeContentView], backing: .buffered, defer: false)
    window.title = "HuskyFight"
    window.titlebarAppearsTransparent = true
    window.backgroundColor = .black
    window.minSize = NSSize(width: 960, height: 600)
    window.collectionBehavior = [.fullScreenPrimary]
    window.isReleasedWhenClosed = false
    window.delegate = self
    window.acceptsMouseMovedEvents = true
    let root = NSView(frame: NSRect(origin: .zero, size: size))
    gameView = GameView(frame: root.bounds)
    gameView.autoresizingMask = [.width, .height]
    gameView.onEscape = { [weak self] in self?.escape() }
    root.addSubview(gameView)
    let menus = MenuHost(model: model)
    menus.frame = root.bounds
    menus.autoresizingMask = [.width, .height]
    root.addSubview(menus)
    window.contentView = root
    window.center()
    window.makeFirstResponder(gameView)
    if quiet { window.orderFrontRegardless(); return }
    window.makeKeyAndOrderFront(nil)
    NSApp.activate()
  }

  /// Keeps the pointer, the keyboard focus and the game thread in step with the current screen.
  private func watchScreen() {
    withObservationTracking { _ = model.screen } onChange: { [weak self] in
      DispatchQueue.main.async { MainActor.assumeIsolated { self?.screenChanged(); self?.watchScreen() } }
    }
  }

  private func screenChanged() {
    let s = model.screen
    pointer.set(s == .inGame && window.isKeyWindow)
    if s == .inGame { window.makeFirstResponder(gameView) }
    if let loop { loop.perform { loop.show(s) } }
  }

  private func escape() {
    switch model.screen {
    case .inGame: model.screen = .paused
    case .paused: model.screen = .inGame
    default: break
    }
  }

  private func handle(_ c: AppModel.Command) {
    guard let loop else { return }
    switch c {
    case .startSolo(let players, let skill): loop.perform { loop.startSolo(players: players, botSkill: skill) }
    case .leave: loop.perform { loop.leaveMatch() }
    case .resume: model.screen = .inGame
    case .spectateNext: loop.perform { loop.spectateNext() }
    case .sound(let name): loop.perform { loop.playInterfaceSound(name) }
    case .browseLAN, .stopBrowsingLAN, .hostLAN, .joinLAN, .startLobbyMatch, .lobbySettings: loop.perform { loop.network(c) }
    case .quit: NSApp.terminate(nil)
    }
  }

  func windowDidBecomeKey(_: Notification) { pointer.set(model.screen == .inGame) }
  func windowDidResignKey(_: Notification) {
    pointer.set(false)
    gameView.input.releaseAll()
    if model.screen == .inGame, automation == nil { model.screen = .paused }
  }

  func applicationShouldTerminateAfterLastWindowClosed(_: NSApplication) -> Bool { true }
  func applicationWillTerminate(_: Notification) {
    pointer.set(false)
    automation?.stop()
    if let loop { loop.perform { loop.leaveMatch() } }
    loop?.stop()
  }

  private func buildMenu() {
    let main = NSMenu(), appItem = NSMenuItem(), viewItem = NSMenuItem()
    let appMenu = NSMenu(title: "HuskyFight"), viewMenu = NSMenu(title: "View")
    appMenu.addItem(withTitle: "About HuskyFight", action: #selector(NSApplication.orderFrontStandardAboutPanel(_:)), keyEquivalent: "")
    appMenu.addItem(.separator())
    appMenu.addItem(withTitle: "Hide HuskyFight", action: #selector(NSApplication.hide(_:)), keyEquivalent: "h")
    appMenu.addItem(withTitle: "Quit HuskyFight", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
    viewMenu.addItem(withTitle: "Toggle Full Screen", action: #selector(NSWindow.toggleFullScreen(_:)), keyEquivalent: "f").keyEquivalentModifierMask = [.command, .control]
    appItem.submenu = appMenu
    viewItem.submenu = viewMenu
    main.addItem(appItem)
    main.addItem(viewItem)
    NSApp.mainMenu = main
  }
}
