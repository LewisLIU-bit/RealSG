#include "topology_map.h"
int main(int argc, char** argv) {
    if (argc != 2) return 2;
    TopologyMap map;
    map.load(argv[1]);
    size_t edges = 0;
    for (const auto& [key, hyp] : map.edge_hypotheses) {
        for (const auto& [id, edge] : hyp.edges) {
            if (!map.object_nodes.count(edge.source_id) || !map.object_nodes.count(edge.target_id)) return 3;
            ++edges;
        }
    }
    for (const auto& [id, node] : map.object_nodes) {
        if (node.visual_embedding.size() != 256 || node.text_embedding.size() != 384) return 4;
    }
    std::cout << "NATIVE_CPP_OK objects=" << map.object_nodes.size() << " edges=" << edges << std::endl;
    return map.object_nodes.empty() ? 5 : 0;
}
