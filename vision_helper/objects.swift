// objects.swift - on-device object identification for drone_video.py (Apple Vision, built-in models, no download).
// Protocol: stdin = repeated [4-byte big-endian length][JPEG bytes]; stdout = one JSON line per frame:
//   {"labels":[[name,conf],...], "boxes":[{"kind":"person|animal:<name>|object","x":..,"y":..,"w":..,"h":..,"conf":..}], "ms":..}
// Box coordinates are normalised 0..1 with origin top-left. Build: swiftc -O objects.swift -o objects
import Foundation
import Vision
import CoreImage

func readExact(_ n: Int) -> Data? {
    var d = Data()
    while d.count < n {
        let chunk = FileHandle.standardInput.readData(ofLength: n - d.count)
        if chunk.isEmpty { return nil }
        d.append(chunk)
    }
    return d
}

func box(_ r: CGRect, _ kind: String, _ c: Float) -> [String: Any] {
    return ["kind": kind, "x": r.minX, "y": 1 - r.maxY, "w": r.width, "h": r.height, "conf": c]
}

while let hdr = readExact(4) {
    let n = hdr.withUnsafeBytes { Int(UInt32(bigEndian: $0.load(as: UInt32.self))) }
    guard let jpg = readExact(n) else { break }
    let t0 = Date()
    var out: [String: Any] = ["labels": [], "boxes": []]
    if let img = CIImage(data: jpg) {
        let h = VNImageRequestHandler(ciImage: img, options: [:])
        let cls = VNClassifyImageRequest()
        let ppl = VNDetectHumanRectanglesRequest()
        let ani = VNRecognizeAnimalsRequest()
        let sal = VNGenerateObjectnessBasedSaliencyImageRequest()
        try? h.perform([cls, ppl, ani, sal])
        let labs = (cls.results ?? []).filter { $0.confidence > 0.15 }.prefix(6).map { [$0.identifier, $0.confidence] as [Any] }
        var boxes: [[String: Any]] = []
        for p in ppl.results ?? [] { boxes.append(box(p.boundingBox, "person", p.confidence)) }
        for a in ani.results ?? [] { boxes.append(box(a.boundingBox, "animal:" + (a.labels.first?.identifier ?? "?"), a.confidence)) }
        if let s = sal.results?.first, let objs = s.salientObjects {
            for o in objs.prefix(5) { boxes.append(box(o.boundingBox, "object", o.confidence)) }
        }
        // where things are: classify a 4 x 3 grid of tiles; each tile's best specific label becomes a box
        let generic: Set<String> = ["structure", "material", "textile", "outdoor", "indoor", "conveyance", "wood_processed",
                                    "sky", "land", "ground"]
        let W = img.extent.width, H = img.extent.height, nx = 4, ny = 3
        for j in 0..<ny { for i in 0..<nx {
            let r = CGRect(x: W * CGFloat(i) / CGFloat(nx), y: H * CGFloat(j) / CGFloat(ny), width: W / CGFloat(nx), height: H / CGFloat(ny))
            let th = VNImageRequestHandler(ciImage: img.cropped(to: r), options: [:])
            let tc = VNClassifyImageRequest()
            try? th.perform([tc])
            if let best = (tc.results ?? []).first(where: { !generic.contains($0.identifier) && $0.confidence > 0.2 }) {
                let nr = CGRect(x: r.minX / W, y: r.minY / H, width: r.width / W, height: r.height / H)
                boxes.append(box(nr, "tile:" + best.identifier, best.confidence))
            }
        } }
        out["labels"] = Array(labs); out["boxes"] = boxes
    }
    out["ms"] = Int(Date().timeIntervalSince(t0) * 1000)
    if let js = try? JSONSerialization.data(withJSONObject: out), let s = String(data: js, encoding: .utf8) {
        print(s); fflush(stdout)
    }
}
