#pragma once
#include <string>
#include "scene.hpp"

// Wczytuje model .obj, normalizuje go do [-0.8, 0.8] i wylicza normalne
bool loadOBJ(const std::string& path, TrianglesSoA& out);

// Wczytuje światła z pliku tekstowego (format linii: x y z r g b)
bool loadLights(const std::string& path, LightsSoA& out);