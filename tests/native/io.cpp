#include <vc/core/PointCollections.hpp>
#include <vc_reader/tifxyz.hpp>
#include <fstream>
#include <iostream>

int main(int argc, char **argv) {
    if (argc != 4) return 1;
    std::ifstream f(argv[1]);
    auto doc = nlohmann::json::parse(f);
    const auto meta = vcr::tifxyz::parseMetadata(doc, argv[1]);
    if (!meta.area || !meta.bbox || *meta.area != doc["area"].get<double>()) return 2;
    if (meta.scale[0] != doc["scale"][1] || meta.scale[1] != doc["scale"][0]) return 3;
    doc["scale"] = {0., 1.};
    try {
        (void)vcr::tifxyz::parseMetadata(doc, argv[1]);
        return 4;
    } catch (const std::invalid_argument&) {}
    PointCollections pc;
    if (!pc.loadFromJSON(argv[2])) return 5;
    const auto &col = pc.getAllCollections().at(1);
    if (col.metadata.absolute_winding_number || col.points.empty()) return 6;
    for (const auto &[id, p] : col.points) {
        if (p.id != id || p.collectionId != 1 || !std::isnan(p.winding_annotation)
            || p.creation_time <= 0) return 7;
    }
    return pc.saveToJSON(argv[3]) ? 0 : 8;
}
