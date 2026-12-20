#include "models.hpp"
#include <algorithm>
#include <iostream>

using namespace examples;

Model package() {
    auto m = grid({8,6,2},{.012,.009,.0007});
    m.axes[2][1] = .0004;
    // Cubic die, matching the original package demonstration.
    auto die = [](double t, double modulus, double expansion) {
        Sample s{t, {}, {}};
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j)
                s.stiffness[i][j] = (i == j ? 166e9 : 64e9)*modulus;
            s.stiffness[i+3][i+3] = 80e9*modulus;
            s.alpha[i] = 2.6e-6*expansion;
        }
        return s;
    };
    m.materials[1] = {25, {die(0,1,1), die(60,.99,1.15), die(150,.97,1.35)}};
    for (int j = 0; j < 6; ++j)
        for (int i = 0; i < 8; ++i)
            m.region[48+8*j+i] = i >= 2 && i < 6 && j >= 1 && j < 5 ? 1 : -1;
    size_t a = 0;
    for (double z : m.axes[2])
        for (double y : m.axes[1])
            for (double x : m.axes[0]) {
                double dx = x-.006, dy = y-.0045;
                m.temperature[a++] = 45+(55+4e4*z)*std::exp(-(dx*dx+dy*dy)/9e-6);
            }
    return m;
}

Model make_case(const std::string& name) {
    if (name == "package") return package();
    if (name == "laminate") return laminate(12,true);
    auto m = grid({3,2,2},{.003,.002,.002});
    m.axes[0][1] = .0006;
    if (name == "free") {
        std::fill(m.region.begin(),m.region.end(),1);
    } else if (name == "fixed") {
        m.prescribed = [](Vec) { return Vec{}; };
    } else if (name == "cooling") {
        m.materials[0].reference = 125;
        for (auto& s : m.materials[0].table) {
            s.alpha[3] = .2*s.alpha[0];
            s.alpha[4] = -.1*s.alpha[1];
            for (int i = 0; i < 6; ++i)
                for (int j = i+1; j < 6; ++j)
                    if (!s.stiffness[i][j])
                        s.stiffness[i][j] = s.stiffness[j][i] = (i+j+1)*1e7;
        }
        std::fill(m.temperature.begin(),m.temperature.end(),15);
    } else if (name == "shear") {
        std::fill(m.temperature.begin(),m.temperature.end(),25);
        m.prescribed = [](Vec p) {
            if (p[2] == 0 || p[2] == .002) return Vec{.001*p[2],0,0};
            return Vec{NAN,NAN,NAN};
        };
    } else {
        throw std::invalid_argument("Expected free, fixed, cooling, shear, laminate or package");
    }
    return m;
}

int main(int argc, char** argv) try {
    auto run = [](const std::string& name) {
        auto model = make_case(name);
        auto r = solve(model,1e-9);
        write_vtu(name+".vtu",model,r);
        double lo = 0, hi = 0;
        for (auto u : r.displacement) {
            lo = std::min(lo,u[2]);
            hi = std::max(hi,u[2]);
        }
        std::cout << name << ".vtu  cells=" << r.elements.size() << "  PCG=" << r.iterations
                  << "  residual=" << r.residual << "  dz_um=" << (hi-lo)*1e6 << '\n';
    };
    if (argc == 1)
        for (auto name : {"free","fixed","cooling","shear","laminate","package"}) run(name);
    for (int i = 1; i < argc; ++i) run(argv[i]);
} catch (const std::exception& ex) {
    std::cerr << ex.what() << '\n';
    return 1;
}
