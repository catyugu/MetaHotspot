#include "material_map.hpp"

#include "expression/expression.hpp"
#include "model/fom.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>

namespace mhs::app::pta {
    namespace {
        // rdleq.materialmap.v1 fixes the five value columns in this order.
        constexpr std::array<std::string_view, 5> cell_properties {"kx", "ky", "kz", "density", "specific_heat"};

        std::invalid_argument json_error(std::string_view detail, std::size_t position)
        {
            return std::invalid_argument(
                "invalid MaterialMap JSON at byte " + std::to_string(position) + ": " + std::string(detail));
        }

        // Minimal streaming JSON reader. The MaterialMap schema is fixed, so a
        // document tree would only add allocation and lifetime overhead.
        class JsonCursor {
        public:
            explicit JsonCursor(std::string_view text) : text_(text) { }

            template <class Field> void object(Field&& field)
            {
                skip_space();
                expect('{');
                skip_space();
                if (consume('}'))
                    return;
                while (true) {
                    const std::string key = string();
                    skip_space();
                    expect(':');
                    field(key);
                    skip_space();
                    if (consume('}'))
                        return;
                    expect(',');
                }
            }

            template <class Element> void array(Element&& element)
            {
                skip_space();
                expect('[');
                skip_space();
                if (consume(']'))
                    return;
                while (true) {
                    element();
                    skip_space();
                    if (consume(']'))
                        return;
                    expect(',');
                }
            }

            std::string string()
            {
                skip_space();
                expect('"');
                std::string result;
                while (true) {
                    if (position_ == text_.size())
                        throw json_error("unterminated string", position_);
                    const char character = text_[position_++];
                    if (character == '"')
                        return result;
                    if (character != '\\') {
                        result += character;
                        continue;
                    }
                    if (position_ == text_.size())
                        throw json_error("unterminated string escape", position_);
                    append_escape(result);
                }
            }

            double number()
            {
                skip_space();
                const char* begin = text_.data() + position_;
                const char* end = text_.data() + text_.size();
                double value = 0.0;
                const auto parsed = std::from_chars(begin, end, value, std::chars_format::general);
                if (parsed.ec != std::errc() || parsed.ptr == begin)
                    throw json_error("expected a number", position_);
                position_ += static_cast<std::size_t>(parsed.ptr - begin);
                if (!std::isfinite(value))
                    throw json_error("non-finite number", position_);
                return value;
            }

            // Accepts any JSON value. Used for fields this adapter does not read.
            void skip_value()
            {
                skip_space();
                if (position_ == text_.size())
                    throw json_error("unexpected end of input", position_);
                switch (text_[position_]) {
                case '{':
                    object([&](const std::string&) { skip_value(); });
                    return;
                case '[':
                    array([&] { skip_value(); });
                    return;
                case '"':
                    (void)string();
                    return;
                case 't':
                    literal("true");
                    return;
                case 'f':
                    literal("false");
                    return;
                case 'n':
                    literal("null");
                    return;
                default:
                    (void)number();
                    return;
                }
            }

            void finish()
            {
                skip_space();
                if (position_ != text_.size())
                    throw json_error("trailing characters", position_);
            }

        private:
            void skip_space()
            {
                while (position_ < text_.size()
                    && (text_[position_] == ' ' || text_[position_] == '\t' || text_[position_] == '\n'
                        || text_[position_] == '\r'))
                    ++position_;
            }

            bool consume(char expected)
            {
                skip_space();
                if (position_ < text_.size() && text_[position_] == expected) {
                    ++position_;
                    return true;
                }
                return false;
            }

            void expect(char expected)
            {
                if (!consume(expected))
                    throw json_error(std::string("expected '") + expected + "'", position_);
            }

            void literal(std::string_view word)
            {
                if (text_.substr(position_, word.size()) != word)
                    throw json_error("invalid literal", position_);
                position_ += word.size();
            }

            void append_escape(std::string& result)
            {
                const char escape = text_[position_++];
                switch (escape) {
                case '"':
                    result += '"';
                    return;
                case '\\':
                    result += '\\';
                    return;
                case '/':
                    result += '/';
                    return;
                case 'b':
                    result += '\b';
                    return;
                case 'f':
                    result += '\f';
                    return;
                case 'n':
                    result += '\n';
                    return;
                case 'r':
                    result += '\r';
                    return;
                case 't':
                    result += '\t';
                    return;
                case 'u':
                    append_code_point(result);
                    return;
                default:
                    throw json_error("unknown string escape", position_ - 1);
                }
            }

            void append_code_point(std::string& result)
            {
                std::uint32_t code = read_hex4();
                if (code >= 0xD800 && code <= 0xDBFF) {
                    if (text_.substr(position_, 2) != "\\u")
                        throw json_error("unpaired high surrogate", position_);
                    position_ += 2;
                    const std::uint32_t low = read_hex4();
                    if (low < 0xDC00 || low > 0xDFFF)
                        throw json_error("invalid low surrogate", position_);
                    code = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00);
                }
                else if (code >= 0xDC00 && code <= 0xDFFF) {
                    throw json_error("unpaired low surrogate", position_);
                }
                append_utf8(result, code);
            }

            std::uint32_t read_hex4()
            {
                if (position_ + 4 > text_.size())
                    throw json_error("truncated unicode escape", position_);
                std::uint32_t code = 0;
                for (int i = 0; i < 4; ++i) {
                    const char character = text_[position_++];
                    code <<= 4;
                    if (character >= '0' && character <= '9')
                        code |= static_cast<std::uint32_t>(character - '0');
                    else if (character >= 'a' && character <= 'f')
                        code |= static_cast<std::uint32_t>(character - 'a' + 10);
                    else if (character >= 'A' && character <= 'F')
                        code |= static_cast<std::uint32_t>(character - 'A' + 10);
                    else
                        throw json_error("invalid unicode escape", position_ - 1);
                }
                return code;
            }

            static void append_utf8(std::string& result, std::uint32_t code)
            {
                if (code <= 0x7F) {
                    result += static_cast<char>(code);
                }
                else if (code <= 0x7FF) {
                    result += static_cast<char>(0xC0 | (code >> 6));
                    result += static_cast<char>(0x80 | (code & 0x3F));
                }
                else if (code <= 0xFFFF) {
                    result += static_cast<char>(0xE0 | (code >> 12));
                    result += static_cast<char>(0x80 | ((code >> 6) & 0x3F));
                    result += static_cast<char>(0x80 | (code & 0x3F));
                }
                else {
                    result += static_cast<char>(0xF0 | (code >> 18));
                    result += static_cast<char>(0x80 | ((code >> 12) & 0x3F));
                    result += static_cast<char>(0x80 | ((code >> 6) & 0x3F));
                    result += static_cast<char>(0x80 | (code & 0x3F));
                }
            }

            std::string_view text_;
            std::size_t position_ = 0;
        };

        std::array<double, 2> read_bounds(JsonCursor& json, std::string_view field)
        {
            std::array<double, 2> bounds {};
            std::size_t count = 0;
            json.array([&] {
                if (count == bounds.size())
                    throw std::invalid_argument("MaterialMap " + std::string(field) + " requires two numbers");
                bounds[count++] = json.number();
            });
            if (count != bounds.size() || !(bounds[0] < bounds[1]))
                throw std::invalid_argument(
                    "MaterialMap " + std::string(field) + " requires two finite increasing numbers");
            return bounds;
        }

        std::size_t read_count(JsonCursor& json, std::string_view field)
        {
            const double value = json.number();
            if (!(value >= 1.0) || value != std::floor(value) || value > 1e9)
                throw std::invalid_argument("MaterialMap " + std::string(field) + " must be a positive integer");
            return static_cast<std::size_t>(value);
        }

        void read_grid(JsonCursor& json, MaterialMap& map)
        {
            bool has_bounds = false;
            bool has_counts = false;
            json.object([&](const std::string& key) {
                if (key == "bounds_mm") {
                    bool has_x = false;
                    bool has_y = false;
                    json.object([&](const std::string& axis) {
                        if (axis == "x") {
                            map.x_bounds = read_bounds(json, "bounds_mm.x");
                            has_x = true;
                        }
                        else if (axis == "y") {
                            map.y_bounds = read_bounds(json, "bounds_mm.y");
                            has_y = true;
                        }
                        else {
                            json.skip_value();
                        }
                    });
                    if (!has_x || !has_y)
                        throw std::invalid_argument("MaterialMap bounds_mm requires x and y");
                    has_bounds = true;
                }
                else if (key == "counts") {
                    bool has_x = false;
                    bool has_y = false;
                    json.object([&](const std::string& axis) {
                        if (axis == "x") {
                            map.columns = read_count(json, "counts.x");
                            has_x = true;
                        }
                        else if (axis == "y") {
                            map.rows = read_count(json, "counts.y");
                            has_y = true;
                        }
                        else {
                            json.skip_value();
                        }
                    });
                    if (!has_x || !has_y)
                        throw std::invalid_argument("MaterialMap counts requires x and y");
                    has_counts = true;
                }
                else {
                    json.skip_value();
                }
            });
            if (!has_bounds || !has_counts)
                throw std::invalid_argument("MaterialMap grid requires bounds_mm and counts");
        }

        void read_layers(JsonCursor& json, MaterialMap& map)
        {
            json.array([&] {
                MaterialMapLayer layer;
                bool has_values = false;
                json.object([&](const std::string& key) {
                    if (key == "name") {
                        layer.name = json.string();
                    }
                    else if (key == "values") {
                        if (has_values)
                            throw std::invalid_argument("MaterialMap layer defines values twice");
                        json.array([&] {
                            std::size_t column = 0;
                            json.array([&] {
                                if (column == cell_properties.size())
                                    throw std::invalid_argument("MaterialMap cell requires five values");
                                layer.values.push_back(json.number());
                                ++column;
                            });
                            if (column != cell_properties.size())
                                throw std::invalid_argument("MaterialMap cell requires five values");
                        });
                        has_values = true;
                    }
                    else {
                        json.skip_value();
                    }
                });
                if (!has_values)
                    throw std::invalid_argument("MaterialMap layer is missing values");
                if (layer.name.empty())
                    layer.name = "layer " + std::to_string(map.layers.size());
                map.layers.push_back(std::move(layer));
            });
            if (map.layers.empty())
                throw std::invalid_argument("MaterialMap requires at least one layer");
        }

        void read_properties(JsonCursor& json)
        {
            std::size_t column = 0;
            json.array([&] {
                if (column == cell_properties.size() || json.string() != cell_properties[column])
                    throw std::invalid_argument("MaterialMap properties must be kx, ky, kz, density, specific_heat");
                ++column;
            });
            if (column != cell_properties.size())
                throw std::invalid_argument("MaterialMap properties must list five names");
        }

        struct CellValueHash {
            std::size_t operator()(const std::array<double, 5>& values) const noexcept
            {
                std::size_t seed = 0;
                for (const double value : values)
                    seed ^= std::hash<double> {}(value) + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2);
                return seed;
            }
        };

        std::size_t grid_cell(const MaterialMap& map, const MaterialMapLayer& layer,
            const MaterialMapPlacement& placement, const mhs::model::Vec3& center, mhs::model::CellId cell)
        {
            const std::size_t counts[2] {map.columns, map.rows};
            std::size_t index[2] {};
            for (std::size_t axis = 0; axis < 2; ++axis) {
                const double position = (center[axis] - placement.origin[axis]) / placement.cell_size[axis];
                if (!(position >= 0.0 && position < static_cast<double>(counts[axis])))
                    throw std::runtime_error(
                        "cell " + std::to_string(cell) + " lies outside MaterialMap layer '" + layer.name + "'");
                index[axis] = static_cast<std::size_t>(position);
            }
            return index[1] * map.columns + index[0];
        }
    } // namespace

    MaterialMap read_material_map(std::string_view json)
    {
        JsonCursor cursor(json);
        MaterialMap map;
        bool has_format = false;
        bool has_properties = false;
        bool has_grid = false;
        bool has_layers = false;
        cursor.object([&](const std::string& key) {
            if (key == "format") {
                if (cursor.string() != "rdleq.materialmap.v1")
                    throw std::invalid_argument("unsupported MaterialMap format (expected rdleq.materialmap.v1)");
                has_format = true;
            }
            else if (key == "properties") {
                read_properties(cursor);
                has_properties = true;
            }
            else if (key == "grid") {
                read_grid(cursor, map);
                has_grid = true;
            }
            else if (key == "layers") {
                read_layers(cursor, map);
                has_layers = true;
            }
            else {
                cursor.skip_value();
            }
        });
        cursor.finish();
        if (!has_format || !has_properties || !has_grid || !has_layers)
            throw std::invalid_argument("MaterialMap requires format, properties, grid and layers");
        if (map.rows == 0 || map.columns > std::numeric_limits<std::size_t>::max() / map.rows)
            throw std::length_error("MaterialMap grid is too large");
        const auto cell_count = map.columns * map.rows;
        if (cell_count > std::numeric_limits<std::size_t>::max() / cell_properties.size())
            throw std::length_error("MaterialMap grid is too large");
        const auto expected = cell_count * cell_properties.size();
        for (const auto& layer : map.layers) {
            if (layer.values.size() != expected)
                throw std::invalid_argument(
                    "MaterialMap layer '" + layer.name + "' does not hold one five-value tuple per grid cell");
            if (std::ranges::any_of(layer.values, [](double value) { return !(value > 0.0); }))
                throw std::invalid_argument(
                    "MaterialMap layer '" + layer.name + "' requires finite positive cell properties");
        }
        return map;
    }

    void apply_material_map(mhs::model::Fom& model, const MaterialMapInput& input)
    {
        if (input.placements.empty())
            return;

        std::unordered_map<mhs::model::MaterialId, std::size_t> by_placeholder;
        by_placeholder.reserve(input.placements.size());
        for (std::size_t i = 0; i < input.placements.size(); ++i) {
            const auto& placement = input.placements[i];
            if (placement.placeholder == mhs::core::invalid_id || placement.map >= input.maps.size()
                || placement.layer >= input.maps[placement.map].layers.size())
                throw std::invalid_argument("MaterialMap placement is not fully resolved");
            if (!(placement.cell_size[0] > 0.0) || !(placement.cell_size[1] > 0.0))
                throw std::invalid_argument("MaterialMap placement cell size must be positive");
            if (!by_placeholder.emplace(placement.placeholder, i).second)
                throw std::logic_error("duplicate MaterialMap placeholder material");
        }

        // Map cells commonly repeat a small set of property tuples; share one
        // constant material per distinct tuple instead of growing the table
        // once per cell.
        std::unordered_map<std::array<double, 5>, mhs::model::MaterialId, CellValueHash> material_by_values;
        auto material_for = [&](const std::array<double, 5>& values) {
            if (const auto found = material_by_values.find(values); found != material_by_values.end())
                return found->second;
            if (model.material_table.size() >= mhs::core::invalid_id)
                throw std::length_error("too many MaterialMap property entries");
            mhs::model::MaterialProps props;
            props.kind = mhs::model::MaterialKind::Solid;
            props.kx = mhs::expression::CompiledExpression::make_constant(values[0]);
            props.ky = mhs::expression::CompiledExpression::make_constant(values[1]);
            props.kz = mhs::expression::CompiledExpression::make_constant(values[2]);
            props.rho = mhs::expression::CompiledExpression::make_constant(values[3]);
            props.c = mhs::expression::CompiledExpression::make_constant(values[4]);
            const auto id = static_cast<mhs::model::MaterialId>(model.material_table.size());
            model.material_table.push_back(std::move(props));
            material_by_values.emplace(values, id);
            return id;
        };

        mhs::core::Vector<bool> resolved(input.placements.size(), false);
        for (mhs::model::CellId cell = 0; cell < model.mesh.cell_count(); ++cell) {
            const auto found = by_placeholder.find(model.cell_material[cell]);
            if (found == by_placeholder.end())
                continue;
            const auto& placement = input.placements[found->second];
            const auto& map = input.maps[placement.map];
            const auto& layer = map.layers[placement.layer];
            const auto values = grid_cell(map, layer, placement, model.mesh.cell(cell).center(), cell);
            const auto offset = values * cell_properties.size();
            if (offset + cell_properties.size() > layer.values.size())
                throw std::invalid_argument("MaterialMap layer '" + layer.name + "' has too few cell values");
            const auto first = layer.values.begin() + static_cast<std::ptrdiff_t>(offset);
            const std::array<double, 5> cell_values {first[0], first[1], first[2], first[3], first[4]};
            model.cell_material[cell] = material_for(cell_values);
            resolved[found->second] = true;
        }

        for (std::size_t i = 0; i < resolved.size(); ++i) {
            if (resolved[i])
                continue;
            const auto& placement = input.placements[i];
            const auto& layer = input.maps[placement.map].layers[placement.layer];
            throw std::runtime_error("MaterialMap layer '" + layer.name + "' has no compiled cells");
        }
    }
} // namespace mhs::app::pta
