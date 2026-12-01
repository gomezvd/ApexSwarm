// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "LocalHarnessKit",
    platforms: [.macOS(.v14)],
    products: [
        .library(name: "LocalHarnessKit", targets: ["LocalHarnessKit"]),
    ],
    targets: [
        .target(name: "LocalHarnessKit"),
        .testTarget(name: "LocalHarnessKitTests", dependencies: ["LocalHarnessKit"]),
    ]
)
