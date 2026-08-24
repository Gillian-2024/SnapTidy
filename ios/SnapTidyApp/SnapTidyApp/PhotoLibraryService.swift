import Photos
import UIKit
import SnapTidyCore

/// 真实 PhotosKit 实现：权限 / 枚举 / 缩略图 / 删除（→「最近删除」30 天安全网）。
/// 只在用户明确选「我的照片」且授权后使用；开发期模拟器一律走 MockPhotoLibrary。
@MainActor
final class PhotoLibraryService: PhotoLibraryServicing {
    /// localIdentifier → PHAsset 缓存，delete 时按 id 回查
    private var assets: [String: PHAsset] = [:]

    func requestAuthorization() async -> Bool {
        let status = await PHPhotoLibrary.requestAuthorization(for: .readWrite)
        return status == .authorized || status == .limited
    }

    func loadCandidates(progress: @escaping (Int, Int) -> Void) async throws -> [PhotoCandidate] {
        let options = PHFetchOptions()
        options.predicate = NSPredicate(format: "mediaType == %d", PHAssetMediaType.image.rawValue)
        options.sortDescriptors = [NSSortDescriptor(key: "creationDate", ascending: true)]
        let result = PHAsset.fetchAssets(with: options)

        var candidates: [PhotoCandidate] = []
        let total = result.count
        for i in 0..<total {
            let asset = result[i]
            assets[asset.localIdentifier] = asset

            // fastFormat 缩略图 → 灰度 → dHash
            let thumb = await requestThumbnail(for: asset)
            let gray = thumb.flatMap { Self.grayPixels($0, width: 128, height: 128) }
            let hash = gray.map { DHash.compute(fromGrayPixels: $0, width: 128, height: 128) } ?? 0

            let width = asset.pixelWidth > 0 ? asset.pixelWidth : 1080
            let height = asset.pixelHeight > 0 ? asset.pixelHeight : 1920
            let quality = Self.qualityScore(gray: gray, pixelWidth: width, pixelHeight: height)
            let ts = asset.creationDate?.timeIntervalSince1970 ?? 0

            candidates.append(PhotoCandidate(id: asset.localIdentifier, timestamp: ts, dHash: hash,
                                             quality: quality, pixelWidth: width, pixelHeight: height))
            progress(i + 1, total)
        }
        return candidates
    }

    func thumbnail(for id: String, targetSize: CGSize) async -> UIImage? {
        guard let asset = assets[id] else { return nil }
        let options = PHImageRequestOptions()
        options.deliveryMode = .highQualityFormat
        options.resizeMode = .fast
        options.isNetworkAccessAllowed = false
        return await withCheckedContinuation { cont in
            PHImageManager.default().requestImage(for: asset, targetSize: targetSize,
                                                  contentMode: .aspectFill, options: options) { img, _ in
                cont.resume(returning: img)
            }
        }
    }

    func delete(ids: [String]) async throws {
        let toDelete = ids.compactMap { assets[$0] }
        guard !toDelete.isEmpty else { return }
        // PHPhotoLibrary.performChanges → 删除进「最近删除」，30 天内可恢复
        try await PHPhotoLibrary.shared().performChanges {
            PHAssetChangeRequest.deleteAssets(toDelete as NSArray)
        }
    }

    // MARK: - 私有

    private func requestThumbnail(for asset: PHAsset) async -> UIImage? {
        let options = PHImageRequestOptions()
        options.deliveryMode = .fastFormat
        options.resizeMode = .fast
        options.isNetworkAccessAllowed = false
        return await withCheckedContinuation { cont in
            PHImageManager.default().requestImage(for: asset, targetSize: CGSize(width: 128, height: 128),
                                                  contentMode: .aspectFill, options: options) { img, _ in
                cont.resume(returning: img)
            }
        }
    }

    /// UIKit → 灰度像素数组（DeviceGray 8bit，无 alpha）
    static func grayPixels(_ image: UIImage, width: Int, height: Int) -> [UInt8]? {
        guard let cg = image.cgImage else { return nil }
        var pixels = [UInt8](repeating: 0, count: width * height)
        let space = CGColorSpaceCreateDeviceGray()
        guard let ctx = CGContext(data: &pixels, width: width, height: height,
                                  bitsPerComponent: 8, bytesPerRow: width, space: space,
                                  bitmapInfo: CGImageAlphaInfo.none.rawValue) else { return nil }
        ctx.draw(cg, in: CGRect(x: 0, y: 0, width: width, height: height))
        return pixels
    }

    /// quality = w1·清晰度 + w2·分辨率归一化（design.md 口径）
    static func qualityScore(gray: [UInt8]?, pixelWidth: Int, pixelHeight: Int) -> Double {
        let clarity: Double
        if let gray, !gray.isEmpty {
            let w = 128
            var sum = 0.0, n = 0
            for y in 0..<128 {
                for x in 0..<128 {
                    let i = y * w + x
                    if x + 1 < w { sum += abs(Double(gray[i]) - Double(gray[i + 1])); n += 1 }
                    if y + 1 < 128 { sum += abs(Double(gray[i]) - Double(gray[i + w])); n += 1 }
                }
            }
            let mean = n > 0 ? sum / Double(n) : 0
            clarity = min(1.0, mean / 40.0) // 经验阈值：相邻梯度均值 40 已算清晰
        } else {
            clarity = 0.5
        }
        let pixels = Double(pixelWidth * pixelHeight)
        let res = min(1.0, pixels / 12_000_000.0) // 1200 万像素封顶
        return 0.6 * clarity + 0.4 * res
    }
}
