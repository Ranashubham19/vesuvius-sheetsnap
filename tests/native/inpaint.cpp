// Bridge raw row-major XYZ float32 test data to Villa's unmodified implementation.
#include <vc/core/util/InpaintSurface.hpp>
#include <iostream>
#include <string>

int main(int argc, char **argv) {
    if (argc != 3) return 1;
    cv::Mat_<cv::Vec3f> points(std::stoi(argv[1]), std::stoi(argv[2]));
    const auto bytes = points.total() * points.elemSize();
    if (!std::cin.read(reinterpret_cast<char *>(points.data), bytes)) return 2;
    const int filled = vc::core::util::inpaintSurfaceHoles(points);
    std::cerr << "Villa inpaintSurfaceHoles filled " << filled << " vertices\n";
    return std::cout.write(reinterpret_cast<char *>(points.data), bytes) ? 0 : 3;
}
