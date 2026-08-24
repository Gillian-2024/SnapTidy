import SwiftUI

struct HomeView: View {
    @Environment(AppViewModel.self) private var viewModel
    @State private var useMock = true
    @State private var showDeniedAlert = false

    var body: some View {
        ZStack {
            Color(red: 0.92, green: 0.91, blue: 0.89)
                .ignoresSafeArea()

            VStack(spacing: 20) {
                Spacer()

                // 顶部：红点「待处理」提示（demo 屏 A 的 widget 文案）
                HStack {
                    Circle().fill(.red).frame(width: 8, height: 8)
                    Text("\(viewModel.groups.count) 组待处理")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    Spacer()
                    Text("📊 今日 \(Int(viewModel.freedMB))MB · 🔥 连续 \(viewModel.daysStreak) 天")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                .padding(.horizontal, 16)

                VStack(spacing: 8) {
                    Text("SnapTidy")
                        .font(.system(size: 38, weight: .black))
                    Text("像抽卡一样整理相册")
                        .font(.subheadline)
                        .foregroundStyle(.secondary)
                }
                .padding(.bottom, 8)

                // 数据源选择：模拟数据（安全）/ 我的照片（需授权）
                Picker("数据源", selection: $useMock) {
                    Text("模拟数据").tag(true)
                    Text("我的照片").tag(false)
                }
                .pickerStyle(.segmented)
                .padding(.horizontal, 32)

                Button {
                    Task { await start() }
                } label: {
                    Text("▶ 点我开始抽卡")
                        .font(.headline).bold()
                        .frame(maxWidth: .infinity)
                        .padding()
                        .background(Color.black)
                        .foregroundColor(.white)
                        .cornerRadius(12)
                }
                .padding(.horizontal, 32)

                Text("所有处理都在设备端完成，照片不会上传。\n删除会进「最近删除」，30 天内可恢复。")
                    .font(.caption2)
                    .foregroundStyle(.secondary)
                    .multilineTextAlignment(.center)

                Spacer()
            }
        }
        .alert("需要照片访问权限", isPresented: $showDeniedAlert) {
            Button("用模拟数据", role: .cancel) { useMock = true }
            Button("去设置", role: .none) {
                if let url = URL(string: UIApplication.openSettingsURLString) {
                    UIApplication.shared.open(url)
                }
            }
        } message: {
            Text("请在「设置 → 隐私与安全 → 照片」中允许 SnapTidy 访问，或先体验模拟数据。")
        }
    }

    private func start() async {
        if useMock {
            await viewModel.start(using: MockPhotoLibrary(), name: "模拟数据")
        } else {
            let real = PhotoLibraryService()
            if await real.requestAuthorization() {
                await viewModel.start(using: real, name: "我的照片")
            } else {
                showDeniedAlert = true
            }
        }
    }
}
