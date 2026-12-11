#include "union_find.hpp"

#include <numeric>
#include <utility>

UnionFind::UnionFind(int n) : parent(n), size(n, 1) { std::iota(parent.begin(), parent.end(), 0); }

int UnionFind::find(int q) {
    if (parent[q] != q) {
        parent[q] = find(parent[q]);
    }
    return parent[q];
}

int UnionFind::unite(int a, int b) {
    a = find(a);
    b = find(b);

    if (a == b) {
        return a;
    }

    // Attach the smaller group to the larger one.
    if (size[a] < size[b]) {
        std::swap(a, b);
    }

    parent[b] = a;
    size[a] += size[b];
    return a;
}