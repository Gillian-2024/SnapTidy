import SwiftUI

/// 屏 C 结算：🎉 + 统计 + 成就 + 再来一组 / 回到首页
struct ResultView: View {
    @Environment(AppViewModel.self) private var viewModel

    var body: some View {
        VStack(spacing: 14) {
            Spacer()

            Text("🎉")
                .font(.system(size: 52))
            Text("这组处理完啦")
                .font(.system(size: 22, weight: .black))

            Text(viewModel.lastSummary)
                .font(.footnote)
                .foregroundStyle(.secondary)
                .multilineTextAlignment(.center)
                .padding(.horizontal, 24)

            VStack(spacing: 8) {
                statRow("今日清理", "\(viewModel.clearedCount)", "张")
                statRow("累计释放", String(format: "%.0f", viewModel.freedMB), "MB")
                statRow("连续天数", "\(viewModel.daysStreak)", "天")
            }

            achievementBox

            Button {
                if viewModel.finished {
                    viewModel.backToHome()
                } else {
                    viewModel.nextGroup()
                }
            } label: {
                Text(viewModel.finished ? "🏠 回到首页" : "🔁 再来一组")
                    .bold()
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 14)
            }
            .buttonStyle(.borderedProminent)
            .tint(.black)

            Spacer()
        }
        .padding(24)
    }

    private func statRow(_ label: String, _ value: String, _ unit: String) -> some View {
        HStack {
            Text(label)
                .font(.subheadline)
            Spacer()
            Text(value)
                .font(.system(size: 17, weight: .bold))
            Text(unit)
                .font(.caption)
                .foregroundStyle(.secondary)
        }
        .padding(14)
        .background(Color(white: 0.96))
        .cornerRadius(12)
    }

    private var achievementBox: some View {
        let title: String
        if viewModel.clearedCount >= 100 {
            title = "「大扫除大师」累计清理首满 100 张"
        } else if viewModel.freedMB >= 500 {
            title = "「断舍离入门」累计释放首个 500MB"
        } else if viewModel.groups.count >= 5 {
            title = "「流水线快手」单日清理超过 5 组"
        } else {
            title = "再接再厉，清理更多相似照片"
        }
        return VStack(alignment: .leading, spacing: 4) {
            Text("🏆 成就")
                .bold()
            Text(title)
                .font(.footnote)
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color(red: 1.0, green: 0.97, blue: 0.88))
        .cornerRadius(12)
    }
}
