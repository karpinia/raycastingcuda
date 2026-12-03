#pragma once
#include <vector>
#include <cstddef>

struct TrianglesSoA {
	size_t count = 0;

	// Wierzchoki V0, V1, V2;
	std::vector<float> v0x, v0y, v0z;
	std::vector<float> v1x, v1y, v1z;
	std::vector<float> v2x, v2y, v2z;

	// Wektory normalne (przed rotacją)
	std::vector<float> nx, ny, nz;

	// Kolor materiału (RGB w zakresie [0,1])
	std::vector<float> r, g, b;

	void clear() {
		count = 0;
		v0x.clear(); v0y.clear(); v0z.clear();
		v1x.clear(); v1y.clear(); v1z.clear();
		v2x.clear(); v2y.clear(); v2z.clear();
		nx.clear(); ny.clear(); nz.clear();
		r.clear(); g.clear(); b.clear();
	}
};

struct LightsSoA {
	size_t count = 0;
	// Pozycja źródła światła
	std::vector<float> px, py, pz;
	// Kolor źródła światła (RGB w zakresie [0,1])
	std::vector<float> r, g, b;
	void clear() {
		count = 0;
		px.clear(); py.clear(); pz.clear();
		r.clear(); g.clear(); b.clear();
	}
};