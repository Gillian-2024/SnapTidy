import UIKit
import SnapTidyCore

/// PhotosKit 层抽象：桥接 PHAsset ↔ Core 的 PhotoCandidate。
/// 真实实现走 PHPhotoLibrary；模拟实现（开发期/演示）不触碰真实照片库。
@MainActor
protocol PhotoLibraryServicing {
    /// 请求照片权限，返回是否可用（authorized 或 limited）
    func requestAuthorization() async -> Bool
    /// 枚举全部候选照片，边扫边回调进度（done / total）
    func loadCandidates(progress: @escaping (Int, Int) -> Void) async throws -> [PhotoCandidate]
    /// 按 id 取缩略图（UI 展示用）
    func thumbnail(for id: String, targetSize: CGSize) async -> UIImage?
    /// 删除指定照片（真实实现走「最近删除」安全网）
    func delete(ids: [String]) async throws
}
