import SwiftUI
import SnapTidyCore

/// 抽卡网格里的单张卡片：缩略图 + 「最佳」徽标 + 序号 + 相似位置
struct PhotoCardView: View {
    let photo: PhotoCandidate
    let index: Int
    let count: Int
    @Environment(AppViewModel.self) private var viewModel
    @State private var image: UIImage?

    var body: some View {
        VStack(spacing: 0) {
            ZStack(alignment: .topLeading) {
                Group {
                    if let image {
                        Image(uiImage: image).resizable()
                    } else {
                        Color(white: 0.92)
                    }
                }
                .aspectRatio(3 / 4, contentMode: .fill)
                .frame(maxWidth: .infinity)

                if viewModel.isBest(photo) {
                    Text("最佳")
                        .font(.system(size: 9, weight: .black))
                        .padding(.horizontal, 5)
                        .padding(.vertical, 2)
                        .background(Color(red: 0.49, green: 0.30, blue: 1.0))
                        .foregroundColor(.white)
                        .cornerRadius(4)
                        .padding(5)
                }

                Text("#\(index + 1)")
                    .font(.system(size: 11, weight: .black))
                    .foregroundColor(.white)
                    .padding(4)
                    .frame(maxWidth: .infinity, alignment: .trailing)
            }
            .frame(maxWidth: .infinity)
            .clipped()

            HStack {
                Text("相似 \(index + 1)/\(count)")
                    .font(.system(size: 10))
                Spacer()
            }
            .padding(6)
        }
        .background(Color.white)
        .cornerRadius(12)
        .overlay(
            RoundedRectangle(cornerRadius: 12)
                .stroke(Color(white: 0.88), lineWidth: 1)
        )
        .task { image = await viewModel.thumbnail(for: photo.id) }
    }
}
