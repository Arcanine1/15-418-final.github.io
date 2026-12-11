#pragma once

#include <vector>

class UnionFind {
  public:
    // Start with n singleton groups, numbered 0 through n - 1.
    explicit UnionFind(int n);

    // Return the root of the group containing q.
    int find(int q);

    // Merge the groups containing a and b and return the resulting root.
    int unite(int a, int b);

  private:
    std::vector<int> parent;
    std::vector<int> size;
};