#include "polyscope/polyscope.h"
#include "polyscope/surface_mesh.h"
#include "obj_reader.h"
#include <iostream>
#include <fstream>
#include <filesystem>
#include <chrono>
#include <cmath>
#include <unordered_map>
#include <set>
#include <algorithm>


// maillage d'origine et parametres (globaux pour l'interface)
std::vector<glm::vec3> vertices;
std::vector<std::vector<int>> faces;
std::string nomMaillage;
int R = 10;
bool utiliserQEM = false;


// Exercice 2

void computeBoundingBox(const std::vector<glm::vec3> &points, glm::vec3 &bmin, glm::vec3 &bmax) {
    bmin = points[0];
    bmax = points[0];

    for (const auto &p : points) {
        bmin.x = std::min(bmin.x, p.x);
        bmin.y = std::min(bmin.y, p.y);
        bmin.z = std::min(bmin.z, p.z);

        bmax.x = std::max(bmax.x, p.x);
        bmax.y = std::max(bmax.y, p.y);
        bmax.z = std::max(bmax.z, p.z);
    }
}

glm::ivec3 getGridCoordinates(const glm::vec3 &p, const glm::vec3 &bmin, float cellSize) {
    int gx = std::floor((p.x - bmin.x) / cellSize);
    int gy = std::floor((p.y - bmin.y) / cellSize);
    int gz = std::floor((p.z - bmin.z) / cellSize);
    return glm::ivec3(gx, gy, gz);
}


// Exercice 3

// remplit vertexCluster et renvoie le nombre de groupes
int computeClusters(const std::vector<glm::vec3> &points, int R, std::vector<int> &vertexCluster) {
    glm::vec3 bmin, bmax;
    computeBoundingBox(points, bmin, bmax);

    float Lx = bmax.x - bmin.x;
    float Ly = bmax.y - bmin.y;
    float Lz = bmax.z - bmin.z;
    float cellSize = std::max(Lx, std::max(Ly, Lz)) / R;

    vertexCluster.resize(points.size());
    std::unordered_map<int, int> cellToCluster; // num cellule -> num groupe
    int nbClusters = 0;

    for (int i = 0; i < points.size(); i++) {
        glm::ivec3 g = getGridCoordinates(points[i], bmin, cellSize);

        // (gx, gy, gz) -> un seul entier pour la map
        int key = g.x + g.y * (R + 1) + g.z * (R + 1) * (R + 1);

        if (cellToCluster.find(key) == cellToCluster.end()) {
            cellToCluster[key] = nbClusters;
            nbClusters++;
        }

        vertexCluster[i] = cellToCluster[key];
    }

    return nbClusters;
}


// Exercice 4

void computeRepresentatives(const std::vector<glm::vec3> &points, const std::vector<int> &vertexCluster,
                            int nbClusters, std::vector<glm::vec3> &simplifiedPoints) {
    std::vector<glm::vec3> sum(nbClusters, glm::vec3(0.0f));
    std::vector<int> count(nbClusters, 0);

    for (int i = 0; i < points.size(); i++) {
        int c = vertexCluster[i];
        sum[c] += points[i];
        count[c]++;
    }

    simplifiedPoints.resize(nbClusters);
    for (int c = 0; c < nbClusters; c++) {
        simplifiedPoints[c] = sum[c] / (float)count[c];
    }
}


// 4.5 : QEM

// pour chaque groupe on cherche le point le plus proche des plans des faces autour
// erreur = somme (n.v + d)^2, le minimum est la solution de A v = -b
// avec A = somme des n n^T et b = somme des d n
void computeRepresentativesQEM(const std::vector<glm::vec3> &points, const std::vector<std::vector<int>> &faces,
                               const std::vector<int> &vertexCluster, int nbClusters, float cellSize,
                               std::vector<glm::vec3> &simplifiedPoints) {
    // on part des barycentres
    computeRepresentatives(points, vertexCluster, nbClusters, simplifiedPoints);

    std::vector<glm::mat3> A(nbClusters, glm::mat3(0.0f));
    std::vector<glm::vec3> b(nbClusters, glm::vec3(0.0f));

    for (int i = 0; i < faces.size(); i++) {
        glm::vec3 p0 = points[faces[i][0]];
        glm::vec3 p1 = points[faces[i][1]];
        glm::vec3 p2 = points[faces[i][2]];

        glm::vec3 n = glm::cross(p1 - p0, p2 - p0);
        if (glm::length(n) == 0.0f) continue;
        n = glm::normalize(n);
        float d = -glm::dot(n, p0);

        // le plan de la face compte pour le groupe de chaque sommet
        for (int k = 0; k < 3; k++) {
            int c = vertexCluster[faces[i][k]];
            A[c] += glm::outerProduct(n, n);
            b[c] += d * n;
        }
    }

    for (int c = 0; c < nbClusters; c++) {
        // A pas inversible (zone plate) : on garde le barycentre
        if (std::abs(glm::determinant(A[c])) < 1e-6f) continue;

        glm::vec3 v = glm::inverse(A[c]) * (-b[c]);

        // point trop loin du groupe : on garde le barycentre
        if (glm::length(v - simplifiedPoints[c]) > cellSize) continue;

        simplifiedPoints[c] = v;
    }
}


// Exercice 5

void rebuildFaces(const std::vector<std::vector<int>> &faces, const std::vector<int> &vertexCluster,
                  std::vector<std::vector<int>> &simplifiedFaces) {
    simplifiedFaces.clear();
    std::set<std::vector<int>> dejaVues; // faces deja ajoutees (triees)

    for (int i = 0; i < faces.size(); i++) {
        int a = vertexCluster[faces[i][0]];
        int b = vertexCluster[faces[i][1]];
        int c = vertexCluster[faces[i][2]];

        // triangle degenere
        if (a == b || b == c || a == c) continue;

        // face dupliquee
        std::vector<int> triee = {a, b, c};
        std::sort(triee.begin(), triee.end());
        if (dejaVues.count(triee) > 0) continue;
        dejaVues.insert(triee);

        simplifiedFaces.push_back({a, b, c});
    }
}


// sauvegarde d'un maillage simplifie en OBJ

void writeOBJ(const std::string &chemin, const std::vector<glm::vec3> &points,
              const std::vector<std::vector<int>> &faces) {
    std::ofstream fichier(chemin);
    for (const auto &p : points) {
        fichier << "v " << p.x << " " << p.y << " " << p.z << "\n";
    }
    for (const auto &f : faces) {
        fichier << "f " << f[0] + 1 << " " << f[1] + 1 << " " << f[2] + 1 << "\n";
    }
}


// Exercice 6 + 5.1

void simplify() {
    auto debut = std::chrono::high_resolution_clock::now();

    std::vector<int> vertexCluster;
    int nbClusters = computeClusters(vertices, R, vertexCluster);

    std::vector<glm::vec3> simplifiedPoints;
    if (utiliserQEM) {
        glm::vec3 bmin, bmax;
        computeBoundingBox(vertices, bmin, bmax);
        float cellSize = std::max(bmax.x - bmin.x, std::max(bmax.y - bmin.y, bmax.z - bmin.z)) / R;
        computeRepresentativesQEM(vertices, faces, vertexCluster, nbClusters, cellSize, simplifiedPoints);
    } else {
        computeRepresentatives(vertices, vertexCluster, nbClusters, simplifiedPoints);
    }

    std::vector<std::vector<int>> simplifiedFaces;
    rebuildFaces(faces, vertexCluster, simplifiedFaces);

    auto fin = std::chrono::high_resolution_clock::now();
    double temps = std::chrono::duration<double, std::milli>(fin - debut).count();

    // 5.1 : stats
    double rhoV = 1.0 - (double)simplifiedPoints.size() / vertices.size();
    double rhoF = 1.0 - (double)simplifiedFaces.size() / faces.size();

    std::cout << "R = " << R
              << " | sommets : " << vertices.size() << " -> " << simplifiedPoints.size()
              << " | faces : " << faces.size() << " -> " << simplifiedFaces.size()
              << " | rhoV : " << 100.0 * rhoV << " % | rhoF : " << 100.0 * rhoF << " %"
              << " | temps : " << temps << " ms" << std::endl;

    std::string methode = "barycentre";
    if (utiliserQEM) methode = "qem";
    std::filesystem::create_directories("../resultats");
    writeOBJ("../resultats/" + nomMaillage + "_R" + std::to_string(R) + "_" + methode + ".obj",
             simplifiedPoints, simplifiedFaces);

    // exo 3 : couleur par groupe sur le maillage d'origine
    auto id = polyscope::getSurfaceMesh("input mesh")
                  ->addVertexScalarQuantity("id", vertexCluster, polyscope::DataType::CATEGORICAL);
    id->setEnabled(true);

    // exo 6 : maillage simplifie a cote de l'original
    glm::vec3 bmin, bmax;
    computeBoundingBox(vertices, bmin, bmax);

    auto simplifiedMesh = polyscope::registerSurfaceMesh("simplified mesh", simplifiedPoints, simplifiedFaces);
    simplifiedMesh->resetTransform();
    simplifiedMesh->translate(glm::vec3(1.2f * (bmax.x - bmin.x), 0.0f, 0.0f));
    simplifiedMesh->setEdgeWidth(1.0);
}


// Exercice 6 : interface

void callback() {
    ImGui::PushItemWidth(100);
    ImGui::SliderInt("Resolution R", &R, 2, 128);
    ImGui::Checkbox("QEM (sinon barycentre)", &utiliserQEM);

    if (ImGui::Button("Simplifier")) {
        simplify();
    }
    ImGui::PopItemWidth();
}


int main(int argc, char **argv) {

    // maillage a charger (bunny par defaut), ex : ./tp ../data/mesh/fandisk.obj
    std::string chemin = "../data/mesh/bunny.obj";
    if (argc > 1) chemin = argv[1];
    nomMaillage = std::filesystem::path(chemin).stem().string();

    // Options
    polyscope::options::autocenterStructures = true;
    polyscope::view::windowWidth = 1024;
    polyscope::view::windowHeight = 1024;

    // Initialize polyscope
    polyscope::init();

    // Exercice 1
    readOBJ(chemin, vertices, faces);

    glm::vec3 bmin, bmax;
    computeBoundingBox(vertices, bmin, bmax);

    std::cout << "Nbr de sommets : " << vertices.size() << std::endl;
    std::cout << "Nbr de faces : " << faces.size() << std::endl;
    std::cout << "Bmin : (" << bmin.x << ", " << bmin.y << ", " << bmin.z << ")" << std::endl;
    std::cout << "Bmax : (" << bmax.x << ", " << bmax.y << ", " << bmax.z << ")" << std::endl;
    std::cout << "Dimensions : " << bmax.x - bmin.x << " x " << bmax.y - bmin.y << " x " << bmax.z - bmin.z << std::endl;

    auto mesh = polyscope::registerSurfaceMesh("input mesh", vertices, faces);
    mesh->resetTransform();
    mesh->setEdgeWidth(1.0);

    // premiere simplification
    simplify();

    // Add the callback
    polyscope::state::userCallback = callback;

    // Show the gui
    polyscope::show();

    return 0;
}
