import Foundation
import Observation
import UIKit
import SnapTidyCore

/// App 顶层状态机：home → loading → draw ⇄ detail → result
enum AppPhase: Equatable {
    case home
    case loading
    case draw
    case result
}

/// 稀有度（来自 demo 的 DING 语言），由组大小派生
struct Rarity {
    let label: String
    let color: UIColor
    let textColor: UIColor
    let note: String
}

@MainActor
@Observable
final class AppViewModel {
    // 顶层状态
    var phase: AppPhase = .home
    var groups: [PhotoGroup] = []
    var currentIndex = 0
    var progressDone = 0
    var progressTotal = 0
    var dataSourceName = "模拟数据"

    // 统计（demo 的结算屏）
    var clearedCount = 0
    var freedMB = 0.0
    var daysStreak = 3
    var keptCount = 0
    var lastSummary = ""

    // 当前组决策：默认保留引擎选出的 best，用户可在详情页覆盖
    var keptIndex = 0

    // 详情页（fullScreenCover）是否展示
    var showDetail = false

    private var service: PhotoLibraryServicing?
    private var thumbCache: [String: UIImage] = [:]

    // MARK: - 计算属性

    var currentGroup: PhotoGroup? {
        guard currentIndex < groups.count else { return nil }
        return groups[currentIndex]
    }

    var finished: Bool {
        currentIndex >= groups.count
    }

    var rarity: Rarity {
        guard let g = currentGroup else {
            return Rarity(label: "COMMON", color: .systemGray2, textColor: .white, note: "")
        }
        switch g.photos.count {
        case 2:
            return Rarity(label: "普通", color: .systemGray2, textColor: .white,
                          note: "普通：重复 / 连拍，建议快速扫一眼")
        case 3:
            return Rarity(label: "RARE", color: UIColor(red: 0.49, green: 0.30, blue: 1.0, alpha: 1), textColor: .white,
                          note: "稀有：值得认真看一眼，系统已有建议")
        case 4:
            return Rarity(label: "EPIC", color: .systemRed, textColor: .white,
                          note: "史诗：有一批高质量照片，别删错了")
        default:
            return Rarity(label: "LEGEND", color: UIColor(red: 1.0, green: 0.63, blue: 0.0, alpha: 1), textColor: .darkText,
                          note: "传说：罕见组！多花 10 秒慢慢挑")
        }
    }

    var keptPhoto: PhotoCandidate? {
        guard let g = currentGroup, keptIndex < g.photos.count else { return nil }
        return g.photos[keptIndex]
    }

    // MARK: - 流程

    func start(using newService: PhotoLibraryServicing, name: String) async {
        service = newService
        dataSourceName = name
        thumbCache = [:]
        progressDone = 0
        progressTotal = 0
        clearedCount = 0
        freedMB = 0
        keptCount = 0
        phase = .loading

        do {
            let candidates = try await newService.loadCandidates { done, total in
                self.progressDone = done
                self.progressTotal = total
            }
            let all = GroupingEngine.group(candidates)
            // 只处理「≥2 张的相似组」，单张组不打扰用户
            groups = all.filter { $0.photos.count >= 2 }
            currentIndex = 0
            if groups.isEmpty {
                lastSummary = "没有发现相似照片组，相册很干净 ✨"
                phase = .result
            } else {
                beginGroup()
            }
        } catch {
            lastSummary = "加载失败：\(error.localizedDescription)"
            phase = .result
        }
    }

    func beginGroup() {
        guard let g = currentGroup else { return }
        keptIndex = g.bestIndex
        phase = .draw
    }

    /// 采纳建议：保留 keptIndex 那张，其余删除
    func accept() async {
        guard let g = currentGroup else { return }
        var toDelete: [String] = []
        for (i, p) in g.photos.enumerated() where i != keptIndex {
            toDelete.append(p.id)
            freedMB += estimatedMB(p)
        }
        await delete(toDelete)
        keptCount += 1
        clearedCount += toDelete.count
        lastSummary = "保留 #\(keptIndex + 1) · 清除 \(toDelete.count) 张 · 释放 \(String(format: "%.1f", freedMB))MB"
        phase = .result
    }

    /// 整组清除
    func deleteAll() async {
        guard let g = currentGroup else { return }
        let ids = g.photos.map(\.id)
        for p in g.photos { freedMB += estimatedMB(p) }
        await delete(ids)
        clearedCount += ids.count
        lastSummary = "整组清除 \(ids.count) 张 · 释放 \(String(format: "%.1f", freedMB))MB"
        phase = .result
    }

    /// 跳过：不动这组
    func skip() {
        lastSummary = "跳过这组 · 先不动它们"
        phase = .result
    }

    /// 结算屏：再来一组 / 全部完成回首页
    func nextGroup() {
        currentIndex += 1
        if finished {
            daysStreak += 1
            lastSummary = "全部处理完成 🎉 共清理 \(clearedCount) 张，释放 \(String(format: "%.1f", freedMB))MB"
        } else {
            beginGroup()
        }
    }

    func backToHome() {
        phase = .home
    }

    func setKept(_ index: Int) {
        keptIndex = index
    }

    func isBest(_ p: PhotoCandidate) -> Bool {
        currentGroup?.best.id == p.id
    }

    func thumbnail(for id: String) async -> UIImage? {
        if let img = thumbCache[id] { return img }
        guard let img = await service?.thumbnail(for: id, targetSize: CGSize(width: 480, height: 480)) else { return nil }
        thumbCache[id] = img
        return img
    }

    private func delete(_ ids: [String]) async {
        guard !ids.isEmpty else { return }
        try? await service?.delete(ids: ids)
    }

    private func estimatedMB(_ p: PhotoCandidate) -> Double {
        Double(p.pixelWidth * p.pixelHeight * 3) / 1_048_576.0
    }
}
