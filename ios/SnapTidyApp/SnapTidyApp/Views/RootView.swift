import SwiftUI

struct RootView: View {
    @Environment(AppViewModel.self) private var viewModel

    var body: some View {
        Group {
            switch viewModel.phase {
            case .home:
                HomeView()
            case .loading:
                LoadingView()
            case .draw:
                DrawView()
            case .result:
                ResultView()
            }
        }
        .animation(.default, value: viewModel.phase)
    }
}
