import UIKit
import SnapTidyCore

/// 模拟数据源（安全铁律：开发期/演示只走这里，**永不触碰真实照片库**）。
/// 合成确定性数据：3 组相似照片（梯度方向不同 → dHash 高 14 位不同桶）+ 2 张孤立。
@MainActor
final class MockPhotoLibrary: PhotoLibraryServicing {
    private var photos: [String: (gray: [UInt8], candidate: PhotoCandidate)] = [:]
    private var cache: [String: UIImage] = [:]

    func requestAuthorization() async -> Bool { true }

    func loadCandidates(progress: @escaping (Int, Int) -> Void) async throws -> [PhotoCandidate] {
        let (cands, map) = generate()
        self.photos = map
        progress(cands.count, cands.count)
        return cands
    }

    func thumbnail(for id: String, targetSize: CGSize) async -> UIImage? {
        if let img = cache[id] { return img }
        guard let p = photos[id] else { return nil }
        let img = Self.render(p.gray)
        cache[id] = img
        return img
    }

    func delete(ids: [String]) async throws {
        // 模拟：仅记录结果，不触碰任何真实照片
    }

    // MARK: - 合成

    private func generate() -> ([PhotoCandidate], [String: (gray: [UInt8], candidate: PhotoCandidate)]) {
        let baseTime: TimeInterval = 1_750_000_000 // 固定起点，结果可复现
        var cands: [PhotoCandidate] = []
        var map: [String: (gray: [UInt8], candidate: PhotoCandidate)] = [:]
        var n = 0

        // 簇：(stepX, stepY, phase, 张数)。不同 (stepX,stepY,phase) → 不同梯度方向 → 不同 hash 桶
        let clusters: [(Int, Int, Int, Int)] = [
            (2, 1, 30, 4),   // 连拍 4 张
            (1, 3, 220, 3),  // 3 张
            (3, 2, 90, 2),   // 2 张
        ]
        for (ci, c) in clusters.enumerated() {
            let base = Self.gradient(stepX: c.0, stepY: c.1, phase: c.2)
            for v in 0..<c.3 {
                var buf = base
                if v > 0 {
                    // 变体：扰动 v·3 个像素的亮度（确定性 LCG）
                    var s = UInt64(ci * 1000 + v)
                    for _ in 0..<(v * 3) {
                        s = s &* 6364136223846793005 &+ 1442695040888963407
                        let idx = Int(s % UInt64(buf.count))
                        buf[idx] = (buf[idx] &+ UInt8((s >> 24) & 0x3F)) & 0xFF
                    }
                }
                let id = "mock-\(n)"
                n += 1
                let hash = DHash.compute(fromGrayPixels: buf, width: 16, height: 16)
                let quality = max(0.4, 0.95 - Double(v) * 0.12) // 首张最清晰，后续递减
                let cand = PhotoCandidate(id: id, timestamp: baseTime + Double(ci * 800) + Double(v),
                                          dHash: hash, quality: quality,
                                          pixelWidth: 3000, pixelHeight: 4000)
                cands.append(cand)
                map[id] = (buf, cand)
            }
        }

        // 孤立照片（无相似者 → 引擎输出单张组 → UI 过滤掉，不打扰用户）
        let solos: [(Int, Int, Int)] = [(1, 5, 150), (5, 1, 40)]
        for s in solos {
            let buf = Self.gradient(stepX: s.0, stepY: s.1, phase: s.2)
            let id = "mock-\(n)"
            n += 1
            let hash = DHash.compute(fromGrayPixels: buf, width: 16, height: 16)
            let cand = PhotoCandidate(id: id, timestamp: baseTime + 4000 + Double(n),
                                      dHash: hash, quality: 0.7,
                                      pixelWidth: 3000, pixelHeight: 4000)
            cands.append(cand)
            map[id] = (buf, cand)
        }
        return (cands, map)
    }

    /// 16×16 对角渐变：x·stepX + y·stepY + phase
    static func gradient(stepX: Int, stepY: Int, phase: Int) -> [UInt8] {
        var buf = [UInt8](repeating: 0, count: 16 * 16)
        for y in 0..<16 {
            for x in 0..<16 {
                buf[y * 16 + x] = UInt8((x * stepX + y * stepY + phase) & 0xFF)
            }
        }
        return buf
    }

    /// 灰度 buffer → UIImage（SwiftUI 端 resizable 放大显示）
    static func render(_ gray: [UInt8]) -> UIImage {
        let w = 16, h = 16
        let provider = CGDataProvider(data: Data(gray) as CFData)!
        let cg = CGImage(width: w, height: h, bitsPerComponent: 8, bitsPerPixel: 8, bytesPerRow: w,
                         space: CGColorSpaceCreateDeviceGray(),
                         bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
                         provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)!
        return UIImage(cgImage: cg)
    }
}
