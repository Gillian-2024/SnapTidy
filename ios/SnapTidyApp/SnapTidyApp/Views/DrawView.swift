import SwiftUI
import SnapTidyCore

/// 屏 B 抽卡：✨ DING + 稀有度色条 + 2×2 预览 + 建议 + 采纳/跳过
struct DrawView: View {
    @Environment(AppViewModel.self) private var viewModel

    var body: some View {
        ScrollView {
            if let group = viewModel.currentGroup {
                VStack(spacing: 16) {
                    HStack {
                        Button {
                            viewModel.backToHome()
                        } label: {
                            Label("首页", systemImage: "house")
                                .font(.caption)
                        }
                        .foregroundStyle(.secondary)
                        Spacer()
                        Text("\(viewModel.currentIndex + 1) / \(viewModel.groups.count)")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                    .padding(.horizontal, 16)
                    .padding(.top, 8)

                    VStack(spacing: 4) {
                        Text("✨ DING!")
                            .font(.system(size: 28, weight: .black))
                        Text("又发现一组相似照片")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                    .padding(.top, 24)

                    rarityBar

                    previewGrid(group)

                    suggestionBox(group)

                    actionButtons

                    statsRow
                }
                .padding(.horizontal, 16)
                .padding(.bottom, 32)
            }
        }
        .fullScreenCover(isPresented: Binding(
            get: { viewModel.showDetail },
            set: { viewModel.showDetail = $0 }
        )) {
            DetailView()
        }
    }

    // MARK: - 稀有度色条

    private var rarityBar: some View {
        let r = viewModel.rarity
        return HStack {
            Spacer()
            Text(r.label)
                .font(.caption.bold())
                .foregroundStyle(Color(r.textColor))
        }
        .padding(.horizontal, 8)
        .frame(maxWidth: .infinity)
        .frame(height: 14)
        .background(Color(r.color))
        .cornerRadius(7)
    }

    // MARK: - 预览网格（≤4 张，超出取前 4）

    private func previewGrid(_ group: PhotoGroup) -> some View {
        let photos = Array(group.photos.prefix(4))
        return LazyVGrid(columns: [GridItem(.flexible(), spacing: 10), GridItem(.flexible(), spacing: 10)],
                         spacing: 10) {
            ForEach(Array(photos.enumerated()), id: \.element.id) { i, photo in
                PhotoCardView(photo: photo, index: i, count: group.photos.count)
                    .onTapGesture { viewModel.showDetail = true }
            }
        }
    }

    // MARK: - 建议

    private func suggestionBox(_ group: PhotoGroup) -> some View {
        let text = "💡 建议：保留 #\(viewModel.keptIndex + 1)（最佳）　" + viewModel.rarity.note
        return Text(text)
            .font(.footnote)
            .padding(12)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(Color(red: 0.95, green: 0.93, blue: 1.0))
            .cornerRadius(10)
    }

    // MARK: - 操作按钮

    private var actionButtons: some View {
        VStack(spacing: 10) {
            HStack(spacing: 10) {
                Button {
                    Task { await viewModel.accept() }
                } label: {
                    Text("✅ 采纳")
                        .bold()
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 13)
                }
                .buttonStyle(.borderedProminent)
                .tint(.black)

                Button {
                    viewModel.skip()
                } label: {
                    Text("⏭ 跳过")
                        .bold()
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 13)
                }
                .buttonStyle(.bordered)
            }

            Button(role: .destructive) {
                Task { await viewModel.deleteAll() }
            } label: {
                Text("🗑 整组清除")
                    .font(.footnote)
            }
        }
    }

    // MARK: - 统计

    private var statsRow: some View {
        HStack {
            Text("🔥 连续 \(viewModel.daysStreak) 天")
            Spacer()
            Text("今日已释放 \(Int(viewModel.freedMB)) MB")
        }
        .font(.caption)
        .foregroundStyle(.secondary)
        .padding(.top, 6)
    }
}
