#pragma once

#include "material_map.hpp"
#include "model/fom_definition.hpp"
#include <tinyxml2.h>

#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace mhs::app::pta::detail {

    inline const tinyxml2::XMLElement* child_by_local_name(const tinyxml2::XMLElement* parent, std::string_view name)
    {
        if (!parent)
            return nullptr;
        for (const tinyxml2::XMLElement* child = parent->FirstChildElement(); child;
            child = child->NextSiblingElement()) {
            std::string_view child_name(child->Name());
            const size_t separator = child_name.rfind(':');
            if (separator != std::string_view::npos)
                child_name.remove_prefix(separator + 1);
            if (child_name == name)
                return child;
        }
        return nullptr;
    }

    inline std::string trim(const std::string& value)
    {
        const size_t first = value.find_first_not_of(" \t\r\n");
        if (first == std::string::npos) {
            return "";
        }
        const size_t last = value.find_last_not_of(" \t\r\n");
        return value.substr(first, last - first + 1);
    }

    inline std::string get_text(const tinyxml2::XMLElement* element)
    {
        if (!element) {
            return "";
        }
        const char* text = element->GetText();
        return text ? trim(text) : "";
    }

    inline double parse_double(const std::string& value)
    {
        std::size_t end = 0;
        const double result = std::stod(value, &end);
        if (end != value.size())
            throw std::invalid_argument("invalid numeric field: " + value);
        return result;
    }

} // namespace mhs::app::pta::detail

namespace mhs::app::pta {

    struct ModelInput {
        mhs::model::FomDefinition model;
        mhs::model::MeshSpec mesh;
        std::optional<MaterialMapInput> material_maps;
    };

    // Parse and normalize the physical model from an already loaded Structure.
    ModelInput read_model(const tinyxml2::XMLElement& structure, bool extraction = false);
} // namespace mhs::app::pta
