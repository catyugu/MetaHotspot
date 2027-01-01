#include "thermo.hpp"
#include <cmath>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <tinyxml2.h>

namespace thermo {
    namespace {
        using namespace std;
        using tinyxml2::XMLElement;

        string required(const XMLElement& e, const char* key)
        {
            auto value = e.Attribute(key);
            if (!value || !*value)
                throw invalid_argument(string("Missing attribute ") + key);
            return value;
        }

        template <class T, size_t N> array<T, N> numbers(const XMLElement& e, const char* key)
        {
            istringstream stream(required(e, key));
            array<T, N> values;
            for (auto& value : values)
                if (!(stream >> value) || !isfinite(value))
                    throw invalid_argument(string("Invalid ") + key);
            if (!(stream >> ws).eof())
                throw invalid_argument(string("Too many values for ") + key);
            return values;
        }

        double scalar(const XMLElement& e, const char* key) { return numbers<double, 1>(e, key)[0]; }

        bool flag(const XMLElement& e, const char* key, bool fallback = false)
        {
            if (!e.Attribute(key))
                return fallback;
            if (e.Attribute(key, "true"))
                return true;
            if (e.Attribute(key, "false"))
                return false;
            throw invalid_argument(string("Expected true or false for ") + key);
        }

        Material material(const XMLElement& e)
        {
            Material m {};

            if (e.Attribute("stiffness")) {
                if (e.Attribute("E_GPa") || e.Attribute("nu") || e.Attribute("alpha_ppm"))
                    throw invalid_argument("Mixed tensor and isotropic properties");
                auto c = numbers<double, 36>(e, "stiffness");
                for (int i = 0; i < 6; ++i)
                    for (int j = 0; j < 6; ++j)
                        m.stiffness[i][j] = c[6 * i + j];
                m.alpha = numbers<double, 6>(e, "alpha");
                return m;
            }
            double young = 1e9 * scalar(e, "E_GPa"), nu = scalar(e, "nu"), alpha = 1e-6 * scalar(e, "alpha_ppm");
            if (!(young > 1e9 && nu > -1 && nu < 0.5))
                throw invalid_argument("Expected E > 1 GPa and -1 < nu < 0.5");
            double mu = young / (2 * (1 + nu)), lambda = 2 * mu * nu / (1 - 2 * nu);
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j)
                    m.stiffness[i][j] = lambda;
                m.stiffness[i][i] += 2 * mu;
                m.stiffness[i + 3][i + 3] = mu;
                m.alpha[i] = alpha;
            }
            return m;
        }

        Fix constraint(const XMLElement& e, const mhs::model::ConformalMesh& mesh)
        {
            Fix f {numbers<int, 3>(e, "min"), numbers<int, 3>(e, "max"), {}};
            int planes = 0, components = 0;
            const char* keys[] = {"ux_um", "uy_um", "uz_um"};
            const char* checked[] = {"fixX", "fixY", "fixZ"};
            for (int d = 0; d < 3; ++d) {
                if (f.lower[d] < 0 || f.lower[d] > f.upper[d] || size_t(f.upper[d]) > mesh.extent(d))
                    throw invalid_argument("Fix outside grid or reversed");
                planes += f.lower[d] == f.upper[d];
                if (flag(e, checked[d])) {
                    f.displacement[d] = 1e-6 * scalar(e, keys[d]);
                    ++components;
                }
            }
            if (planes != 1 || !components)
                throw invalid_argument("Fix requires a rectangle and at least one displacement");
            return f;
        }
    }

    optional<Model> read_model(
        const char* path, const mhs::model::FomDefinition& definition, const mhs::model::Fom& fom)
    {
        tinyxml2::XMLDocument doc;
        if (doc.LoadFile(path) != tinyxml2::XML_SUCCESS)
            throw runtime_error(doc.ErrorStr());
        auto root = doc.FirstChildElement("Mechanics");
        if (!root)
            throw invalid_argument("Expected Mechanics root");
        if (root->Attribute("thermalSolver") && !root->Attribute("thermalSolver", "FVM"))
            throw invalid_argument("This application only supports FVM heat transfer");
        if (!flag(*root, "enabled"))
            return nullopt;
        Model model;
        const auto order = required(*root, "order");
        if (order == "1")
            model.order = Order::Linear;
        else if (order == "2")
            model.order = Order::Quadratic;
        else
            throw invalid_argument("Expected FEM order 1 or 2");
        model.reference = scalar(*root, "reference_C") + 273.15;
        if (model.reference < 0)
            throw invalid_argument("Reference temperature below absolute zero");
        set<string> used;
        for (auto id : fom.cell_material)
            if (fom.material_table[id].kind == mhs::model::MaterialKind::Solid)
                used.emplace(definition.materials[id].name);
        map<string, int> ids;
        for (auto e = root->FirstChildElement(); e; e = e->NextSiblingElement()) {
            string_view tag = e->Name();
            if (tag == "Material") {
                auto name = required(*e, "name");
                if (!used.contains(name))
                    continue;
                if (!ids.emplace(name, int(model.materials.size())).second)
                    throw invalid_argument("Duplicate material " + name);
                model.materials.push_back(material(*e));
            }
            else if (tag == "Fix")
                model.constraints.push_back(constraint(*e, fom.mesh));
            else
                throw invalid_argument("Unknown mechanics element " + string(tag));
        }
        if (model.constraints.empty())
            throw invalid_argument("Missing displacement constraints");
        for (auto id : fom.cell_material) {
            if (fom.material_table[id].kind == mhs::model::MaterialKind::Fluid) {
                model.region.push_back(-1);
                continue;
            }
            const auto& name = definition.materials[id].name;
            if (!ids.contains(name))
                throw invalid_argument("Missing mechanical material " + name);
            model.region.push_back(ids.at(name));
        }
        return model;
    }
}
