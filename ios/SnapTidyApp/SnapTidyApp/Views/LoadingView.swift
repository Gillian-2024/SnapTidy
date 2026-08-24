import SwiftUI

struct LoadingView: View {
    @Environment(AppViewModel.self) private var viewModel

    var body: some View {
        VStack(spacing: 16) {
            ProgressView()
                .controlSize(.large)
            if viewModel.progressTotal > 0 {
                Text("扫描照片 \(viewModel.progressDone)/\(viewModel.progressTotal)")
            } else {
                Text("扫描照片…")
            }
            Text("在设备端计算，不上传任何照片")
                .font(.caption2)
                .foregroundStyle(.secondary)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }
}
