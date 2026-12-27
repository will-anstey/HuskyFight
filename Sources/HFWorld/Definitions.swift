import Foundation
import HFCore
import simd

// HFCore's file format structs are only ever read from JSON and have no public initialisers. Code that makes a world without
// files goes the same way.

private func decode<T: Decodable>(_ fields: [String: any Encodable]) -> T {
  do {
    let object = try fields.mapValues { try JSONSerialization.jsonObject(with: JSONEncoder().encode($0), options: .fragmentsAllowed) }
    return try JSONDecoder().decode(T.self, from: JSONSerialization.data(withJSONObject: object))
  } catch { fatalError("definition of \(T.self): \(error)") }
}

extension DoorDef {
  public static func make(id: Int, kind: Kind, position: SIMD3<Float>, yaw: Float, width: Float, height: Float, prefab: String, exterior: Bool) -> DoorDef {
    decode(["id": id, "kind": kind, "position": position, "yaw": yaw, "width": width, "height": height, "prefab": prefab, "exterior": exterior])
  }
}

extension RoomDef {
  public static func make(name: String, type: String, floor: Int, bounds: AABB) -> RoomDef {
    decode(["name": name, "type": type, "floor": floor, "bounds": bounds])
  }
}

extension FloorDef {
  public static func make(level: Int, y: Float, ceiling: Float) -> FloorDef { decode(["level": level, "y": y, "ceiling": ceiling]) }
}

extension PointOfInterest {
  public static func make(name: String, center: SIMD3<Float>, radius: Float, lootTier: Float) -> PointOfInterest {
    decode(["name": name, "center": center, "radius": radius, "lootTier": lootTier])
  }
}

extension ChunkMeta {
  public static func make(id: String, name: String, bounds: AABB, prefabs: [String] = [], doors: [DoorDef], rooms: [RoomDef], floors: [FloorDef], elevators: [ElevatorDef] = [], enterable: Bool) -> ChunkMeta {
    decode(["id": id, "name": name, "bounds": bounds, "sections": [Int](), "prefabs": prefabs, "doors": doors, "rooms": rooms, "floors": floors, "elevators": elevators, "enterable": enterable])
  }
}

extension ElevatorDef {
  /// stops from the bottom to the top. rear: the door of this stop is at the back of the cab.
  public static func make(id: Int = 0, name: String, position: SIMD3<Float>, yaw: Float, width: Float = 1.9, depth: Float = 1.6, height: Float = 2.4, doorWidth: Float = 1.1,
                          stops: [(name: String, y: Float, rear: Bool)]) -> ElevatorDef {
    struct Stop: Encodable { var level: Int; var name: String; var y: Float; var rear: Bool }
    return decode(["id": id, "name": name, "position": position, "yaw": yaw, "width": width, "depth": depth, "height": height, "doorWidth": doorWidth,
                   "stops": stops.enumerated().map { Stop(level: $0, name: $1.name, y: $1.y, rear: $1.rear) }])
  }
}

extension TrainLine {
  /// stops: metres along the path and seconds.
  public static func make(line: String, name: String, path: [SIMD3<Float>], cars: Int, mesh: String, carLength: Float, gap: Float = 0.05, speed: Float, headway: Float, offset: Float = 0,
                          stops: [(at: Float, dwell: Float)] = []) -> TrainLine {
    decode(["line": line, "name": name, "path": path, "cars": cars, "mesh": mesh, "carLength": carLength, "gap": gap, "speed": speed, "headway": headway, "offset": offset,
            "stops": stops.map { ["at": $0.at, "dwell": $0.dwell] }])
  }
}

extension CampusManifest {
  public static func make(name: String, playBounds: AABB, stormStartRadius: Float, chunks: [String], pois: [PointOfInterest], minimapRect: SIMD4<Float>, trains: [TrainLine] = []) -> CampusManifest {
    decode(["name": name, "attribution": "", "playBounds": playBounds, "stormStartRadius": stormStartRadius, "chunks": chunks, "pois": pois, "minimapRect": minimapRect, "trains": trains])
  }
}
