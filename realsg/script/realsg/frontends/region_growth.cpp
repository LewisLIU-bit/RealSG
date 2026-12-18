#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <numeric>
#include <vector>

using I = std::int64_t;
using V = std::vector<I>;
using ExactAffinity = double (*)(const I *, I, I);

extern "C" int realsg_region_growth(
    I n, const I *ptr, const I *indices, const double *values,
    const double *centroids, const double *member_count,
    const I *initial, double threshold, I *labels, I *sizes,
    I *counters, ExactAffinity exact, int safe) {
  try {
    if (n < 0 || n > 100000 || !ptr || !indices || !values ||
        !centroids || !member_count || !labels || !sizes || !counters) {
      return -1;
    }
    if (n == 0) return 0;

    const I virtual_limit = 10 * n;
    I next_virtual = 2 * n;
    std::vector<I> parent(virtual_limit);
    std::vector<I> size(virtual_limit, 1);
    std::vector<V> members(virtual_limit);
    std::iota(parent.begin(), parent.end(), 0);
    for (I i = 0; i < n; ++i) {
      parent[i] = n + i;
      members[n + i].push_back(i);
    }
    auto find_root = [&](I value) {
      I current = value;
      while (parent[current] != current) {
        parent[current] = parent[parent[current]];
        current = parent[current];
      }
      return current;
    };
    auto join = [&](I first, I second) {
      I left = find_root(first), right = find_root(second);
      if (left == right) return;
      if (size[left] < size[right]) std::swap(left, right);
      V merged;
      merged.reserve(static_cast<std::size_t>(size[left] + size[right]));
      std::merge(members[left].begin(), members[left].end(),
                 members[right].begin(), members[right].end(),
                 std::back_inserter(merged));
      parent[right] = left;
      size[left] += size[right];
      members[left].swap(merged);
      V().swap(members[right]);
    };

    if (initial) {
      V order(static_cast<std::size_t>(n));
      std::iota(order.begin(), order.end(), 0);
      std::stable_sort(order.begin(), order.end(),
                       [&](I a, I b) { return initial[a] < initial[b]; });
      for (I begin = 0; begin < n;) {
        I end = begin + 1;
        while (end < n && initial[order[begin]] == initial[order[end]]) ++end;
        for (I i = begin + 1; i < end; ++i) join(order[begin], order[i]);
        begin = end;
      }
    }

    std::vector<unsigned char> processed(static_cast<std::size_t>(n), 0);
    std::vector<I> seen(static_cast<std::size_t>(n), -1);
    auto affinity = [&](const V &region, I neighbor) {
      long double numerator = 0.0L, denominator = 0.0L;
      I cursor = ptr[neighbor], stop = ptr[neighbor + 1];
      for (I member : region) {
        const double dx = centroids[3 * member] - centroids[3 * neighbor];
        const double dy = centroids[3 * member + 1] - centroids[3 * neighbor + 1];
        const double dz = centroids[3 * member + 2] - centroids[3 * neighbor + 2];
        double distance = std::sqrt((dx * dx + dy * dy) + dz * dz);
        if (distance == 0.0) distance = 0.0001;
        const double weight = member_count[member] / distance;
        while (cursor < stop && indices[cursor] < member) ++cursor;
        if (cursor < stop && indices[cursor] == member)
          numerator += static_cast<long double>(values[cursor]) * weight;
        denominator += weight;
      }
      ++counters[0];
      return denominator == 0.0L ? 0.0 :
             static_cast<double>(numerator / denominator);
    };

    for (I node = 0; node < n; ++node) {
      if (processed[node]) continue;
      std::deque<I> queue;
      queue.push_back(node);
      processed[node] = 1;
      seen[node] = node;
      while (!queue.empty()) {
        I current = queue.front();
        queue.pop_front();
        for (I edge = ptr[current]; edge < ptr[current + 1]; ++edge) {
          I neighbor = indices[edge];
          if (neighbor == current || seen[neighbor] == node) continue;
          I root_a = find_root(current), root_b = find_root(neighbor);
          if (root_a == root_b) continue;
          const V &region_a = members[root_a];
          double score_a = affinity(region_a, neighbor);
          if (safe && std::abs(score_a - threshold) <= 1e-10) {
            ++counters[3];
            score_a = exact ? exact(region_a.data(), static_cast<I>(region_a.size()), neighbor)
                            : score_a;
            if (!std::isfinite(score_a)) return -4;
          }
          if (score_a < threshold) continue;
          if (size[root_b] > 1) {
            V region_b;
            region_b.reserve(static_cast<std::size_t>(size[root_b] - 1));
            for (I member : members[root_b]) if (member != neighbor) region_b.push_back(member);
            double score_b = affinity(region_b, neighbor);
            if (safe && std::abs(score_a - score_b) <= 1e-10) {
              ++counters[3];
              score_a = exact ? exact(region_a.data(), static_cast<I>(region_a.size()), neighbor)
                              : score_a;
              score_b = exact ? exact(region_b.data(), static_cast<I>(region_b.size()), neighbor)
                              : score_b;
              if (!std::isfinite(score_a) || !std::isfinite(score_b)) return -4;
            }
            if (score_a <= score_b) continue;
            if (next_virtual >= virtual_limit) return -2;
            members[root_b].swap(region_b);
            --size[root_b];
            parent[neighbor] = next_virtual;
            members[next_virtual].push_back(neighbor);
            ++next_virtual;
            ++counters[1];
          }
          processed[neighbor] = 1;
          seen[neighbor] = node;
          queue.push_back(neighbor);
          join(current, neighbor);
          ++counters[2];
        }
      }
    }
    std::fill(sizes, sizes + virtual_limit, 0);
    for (I i = 0; i < n; ++i) {
      I root = find_root(i);
      labels[i] = root;
      sizes[root] = size[root];
    }
    return 0;
  } catch (...) {
    return -3;
  }
}
