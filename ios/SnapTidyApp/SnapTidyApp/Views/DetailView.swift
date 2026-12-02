import SwiftUI
import SnapTidyCore

/// 屏 D 大图查看：位置指示 + 页码左右滑 + 「保留此张」覆盖系统建议
struct DetailView: View {
    @Environment(AppViewModel.self) private var viewModel
    @Environment(\.dismiss) private var dismiss
    @State private var selection = 0

    private var group: PhotoGroup? { viewModel.currentGroup }

    var body: some View {
        NavigationStack {
            VStack(spacing: 0) {
                if let group {
                    topBar(group)

                    TabView(selection: $selection) {
                        ForEach(Array(group.photos.enumerated()), id: \.element.id) { i, photo in
                            PhotoDetailPage(photo: photo, index: i)
                                .tag(i)
                        }
                    }
                    .tabViewStyle(.page(indexDisplayMode: .never))

                    bottomBar(group)
                }
            }
            .background(Color(white: 0.96))
        }
    }

    private func topBar(_ group: PhotoGroup) -> some View {
        HStack(spacing: 12) {
            Button {
                viewModel.backToHome()
            } label: {
                Label("首页", systemImage: "house")
                    .font(.caption)
            }
            .foregroundStyle(.secondary)

            Text("\(selection + 1) / \(group.photos.count)")
                .font(.caption)
                .foregroundStyle(.secondary)
            Spacer()
            Button("✕") { dismiss() }
                .font(.headline)
                .padding(.horizontal, 6)
                .padding(.vertical, 4)
                .background(Color.secondary.opacity(0.15), in: Capsule())
        }
        .padding(.horizontal, 16)
        .padding(.top, 8)
    }

    private func bottomBar(_ group: PhotoGroup) -> some View {
        let isKept = selection == viewModel.keptIndex
        return HStack {
            Button {
                viewModel.setKept(selection)
            } label: {
                Label(isKept ? "已保留" : "保留此张", systemImage: "checkmark")
                    .bold()
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 14)
            }
            .buttonStyle(.borderedProminent)
            .tint(isKept ? .green : .black)
        }
        .padding(16)
    }
}

/// 单张大图页：图片 + 信息（最佳 / 已保留 / 分辨率）
struct PhotoDetailPage: View {
    let photo: PhotoCandidate
    let index: Int
    @Environment(AppViewModel.self) private var viewModel
    @State private var image: UIImage?

    var body: some View {
        VStack(spacing: 12) {
            Group {
                if let image {
                    Image(uiImage: image).resizable()
                } else {
                    Color(white: 0.9)
                }
            }
            .aspectRatio(3 / 4, contentMode: .fit)
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .cornerRadius(16)
            .clipped()

            Text(infoText)
                .font(.footnote)
                .foregroundStyle(.secondary)
        }
        .padding(16)
        .task { image = await viewModel.thumbnail(for: photo.id) }
    }

    private var infoText: String {
        var parts: [String] = []
        if viewModel.isBest(photo) { parts.append("最佳") }
        if viewModel.currentGroup?.photos[viewModel.keptIndex].id == photo.id { parts.append("已保留") }
        parts.append("\(photo.pixelWidth)×\(photo.pixelHeight)")
        return parts.joined(separator: " · ")
    }
}
