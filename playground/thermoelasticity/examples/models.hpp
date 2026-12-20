#pragma once
#include "../thermo.hpp"

#include <cmath>
#include <stdexcept>

namespace examples {
using namespace thermo;

inline Material substrate() {
    Matrix c{{{36,7,4,0,0,3}, {7,24,3,0,0,2}, {4,3,12,0,0,0},
              {0,0,0,5,1,0}, {0,0,0,1,6,0}, {3,2,0,0,0,9}}};
    auto sample = [&](double t, double modulus, double expansion) {
        Sample s{t, c, {13,19,40,0,0,4}};
        for (auto& row : s.stiffness)
            for (auto& v : row) v *= modulus*1e9;
        for (auto& v : s.alpha) v *= expansion*1e-6;
        return s;
    };
    return {25, {sample(0,1,1), sample(60,.91,1.1), sample(150,.65,1.4)}};
}

inline Material isotropic(double young, double nu, double alpha) {
    double mu = young/(2*(1+nu)), lambda = 2*mu*nu/(1-2*nu);
    Sample s{0, {}, {alpha,alpha,alpha,0,0,0}};
    for (int i = 0; i < 6; ++i) {
        if (i < 3)
            for (int j = 0; j < 3; ++j) s.stiffness[i][j] = lambda;
        s.stiffness[i][i] += i < 3 ? 2*mu : mu;
    }
    Sample end = s;
    end.temperature = 150;
    return {25, {s,end}};
}

inline Model grid(Index count, Vec lengths) {
    Model m;
    for (int d = 0; d < 3; ++d)
        for (int i = 0; i <= count[d]; ++i)
            m.axes[d].push_back(lengths[d]*(double(i)/count[d]));
    m.temperature.assign((count[0]+1)*(count[1]+1)*(count[2]+1), 100);
    m.region.assign(count[0]*count[1]*count[2], 0);
    m.materials = {substrate(), isotropic(130e9,.28,2.6e-6)};
    m.prescribed = [lengths](Vec p) {
        Vec u{NAN,NAN,NAN};
        if (p[2] == 0) {
            if (p[0] == 0 && p[1] == 0) u = {};
            if (p[0] == lengths[0] && p[1] == 0) u[1] = u[2] = 0;
            if (p[0] == 0 && p[1] == lengths[1]) u[2] = 0;
        }
        return u;
    };
    return m;
}

// Same physical dimensions, layer interface and loads across all resolutions.
inline Model laminate(int n, bool plate) {
    int nz = plate ? 2 : n;
    double height = plate ? .001 : .01;
    auto m = grid({n,n,nz}, {.01,.01,height});
    for (int k = 0; k < nz; ++k)
        for (int j = 0; j < n*n; ++j) m.region[k*n*n+j] = k >= nz/2;
    size_t a = 0;
    for (double z : m.axes[2])
        for (double y : m.axes[1])
            for (double x : m.axes[0])
                m.temperature[a++] = 40 + 50*z/height + 30*(x/.01)*(y/.01);
    m.prescribed = [](Vec p) {
        return p[0] == 0 ? Vec{} : Vec{NAN,NAN,NAN};
    };
    return m;
}
} // namespace examples
