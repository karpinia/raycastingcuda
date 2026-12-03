#include "parser.hpp"
#include <fstream>
#include <sstream>
#include <iostream>
#include <cmath>
#include <algorithm>
#include <limits>

struct Vec3 { float x, y, z; };

bool loadOBJ(const std::string& path, TrianglesSoA& out) {
    out.clear();
    std::ifstream file(path);
    if (!file.is_open()) {
        std::cerr << "Nie można otworzyć pliku OBJ: " << path << std::endl;
        return false;
    }

    std::vector<Vec3> verts;
    std::string line;

    float minX = 1e30f, minY = 1e30f, minZ = 1e30f;
    float maxX = -1e30f, maxY = -1e30f, maxZ = -1e30f;

    // 1. Wczytanie wierzchołków i ścian
    struct FaceIdx { int a, b, c; };
    std::vector<FaceIdx> faces;

    while (std::getline(file, line)) {
        if (line.size() < 2) continue;
        std::istringstream ss(line);
        std::string prefix;
        ss >> prefix;

        if (prefix == "v") {
            Vec3 v;
            ss >> v.x >> v.y >> v.z;
            verts.push_back(v);
            minX = std::min(minX, v.x); maxX = std::max(maxX, v.x);
            minY = std::min(minY, v.y); maxY = std::max(maxY, v.y);
            minZ = std::min(minZ, v.z); maxZ = std::max(maxZ, v.z);
        }
        else if (prefix == "f") {
            std::vector<int> idx;
            std::string token;
            while (ss >> token) {
                // Wyciągamy tylko pierwszy indeks sprzed ukośnika (np. "12/4/7" -> 12)
                int vIdx = std::stoi(token.substr(0, token.find('/')));
                if (vIdx < 0) vIdx = static_cast<int>(verts.size()) + vIdx;
                else vIdx -= 1; // OBJ indeksuje od 1
                idx.push_back(vIdx);
            }
            // Triangulacja wachlarzowa (obsługuje trójkąty i wielokąty)
            for (size_t i = 1; i + 1 < idx.size(); ++i) {
                faces.push_back({ idx[0], idx[i], idx[i + 1] });
            }
        }
    }

    if (verts.empty() || faces.empty()) {
        std::cerr << "Plik OBJ jest pusty lub uszkodzony!" << std::endl;
        return false;
    }

    // 2. Normalizacja wierzchołków do zakresu [-0.8, 0.8]
    float cx = 0.5f * (minX + maxX);
    float cy = 0.5f * (minY + maxY);
    float cz = 0.5f * (minZ + maxZ);
    float maxExtent = std::max({ maxX - minX, maxY - minY, maxZ - minZ });
    float scale = (maxExtent > 0.0f) ? (1.6f / maxExtent) : 1.0f;

    for (auto& v : verts) {
        v.x = (v.x - cx) * scale;
        v.y = (v.y - cy) * scale;
        v.z = (v.z - cz) * scale;
    }

    // 3. Wypełnienie tablic SoA i policzenie normalnych
    out.count = faces.size();
    out.v0x.reserve(out.count); out.v0y.reserve(out.count); out.v0z.reserve(out.count);
    out.v1x.reserve(out.count); out.v1y.reserve(out.count); out.v1z.reserve(out.count);
    out.v2x.reserve(out.count); out.v2y.reserve(out.count); out.v2z.reserve(out.count);
    out.nx.reserve(out.count);  out.ny.reserve(out.count);  out.nz.reserve(out.count);
    out.r.reserve(out.count);   out.g.reserve(out.count);   out.b.reserve(out.count);

    for (const auto& f : faces) {
        const Vec3& a = verts[f.a];
        const Vec3& b = verts[f.b];
        const Vec3& c = verts[f.c];

        // Iloczyn wektorowy (b - a) x (c - a)
        float ux = b.x - a.x, uy = b.y - a.y, uz = b.z - a.z;
        float vx = c.x - a.x, vy = c.y - a.y, vz = c.z - a.z;
        float nx = uy * vz - uz * vy;
        float ny = uz * vx - ux * vz;
        float nz = ux * vy - uy * vx;
        float len = std::sqrt(nx * nx + ny * ny + nz * nz);
        if (len > 1e-8f) { nx /= len; ny /= len; nz /= len; }

        out.v0x.push_back(a.x); out.v0y.push_back(a.y); out.v0z.push_back(a.z);
        out.v1x.push_back(b.x); out.v1y.push_back(b.y); out.v1z.push_back(b.z);
        out.v2x.push_back(c.x); out.v2y.push_back(c.y); out.v2z.push_back(c.z);

        out.nx.push_back(nx); out.ny.push_back(ny); out.nz.push_back(nz);

        // Bazowy kolor modelu (jasnoszary, dobrze przyjmuje kolorowe światła)
        out.r.push_back(0.85f); out.g.push_back(0.85f); out.b.push_back(0.85f);
    }

    return true;
}

bool loadLights(const std::string& path, LightsSoA& out) {
    out.clear();
    std::ifstream file(path);
    if (!file.is_open()) {
        std::cerr << "Nie można otworzyć pliku świateł: " << path << std::endl;
        return false;
    }

    std::string line;
    while (std::getline(file, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ss(line);
        float px, py, pz, r, g, b;
        if (ss >> px >> py >> pz >> r >> g >> b) {
            out.px.push_back(px); out.py.push_back(py); out.pz.push_back(pz);
            out.r.push_back(r);   out.g.push_back(g);   out.b.push_back(b);
            out.count++;
        }
    }
    return out.count > 0;
}