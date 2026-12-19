# LumV5 Language Specification

This reference describes the Luminary version 5 scene file format implemented in this repository. LumV5 is a typed language for reading and updating renderer state and named scene resources. A file is compiled to in-memory instructions and then applied to a Luminary host. It is not a general-purpose scripting language or a portable bytecode format.

The supported authoring grammar is given separately from implementation quirks. An input that happens to pass a compiler check is not necessarily a meaningful program. The [version 4 reference](LumFileDocsV4.md) describes a different file format.

- [File form](#1-file-form), [lexical structure](#2-lexical-structure), and [grammar](#3-syntax)
- [Static semantics](#4-static-semantics) and [execution model](#5-execution-model)
- [Built-in types](#6-built-in-type-registry), [members and defaults](#7-member-and-default-reference), and [enums](#8-symbolic-enum-registry)
- [Asset resolution](#9-asset-resolution), [serialization](#10-serialization), and [diagnostics](#11-diagnostics-and-limits)
- [Examples](#12-examples) and [implementation references](#13-implementation-references)

## 1. File Form

A canonical file begins with the following two lines, with no BOM or leading whitespace:

```text
Luminary
Version 5
```

The first line must be exactly `Luminary` followed by LF or CRLF. The reader accepts a second-line word starting with `v` or `V`, followed by one or more spaces or tabs and a decimal version number. Only spaces, tabs, CR, and LF may follow that number on the header line. Use `Version 5` when writing files. The loader currently accepts major versions 4 and 5 and dispatches to different parsers. There is no separate LumV5 minor-version directive.

The body starts immediately after the version line. An empty or comment-only body is valid and emits no scene instructions. An embedded NUL in the body is rejected. The loader caps the body at 4,294,967,294 bytes; available memory and other implementation limits can impose lower practical bounds.

## 2. Lexical Structure

Space, tab, CR, and LF separate tokens. A `#` at the start of the next token starts a comment through LF or end of file. A `#` inside a string is data; put whitespace or punctuation before an inline comment to ensure it is recognized. Newlines do not terminate statements. For ordinary source tokens the tokenizer starts at file line 3, column 0; LF increments the line and resets the column, CR does not advance the column, and tabs count as one column.

The only operator is `=`. Separators are `;`, `[`, `]`, `.`, `,`, `{`, and `}`. There are no keywords. Built-in type names are recognized as case-sensitive identifiers; `true`, `false`, and registered symbolic enum names are case-sensitive literals, not identifiers.

The tokenizer does not enforce a typical letter-and-digit identifier grammar. An identifier is a run of non-delimiter bytes that is not recognized as another token and fits within 255 bytes. In useful programs, bare identifiers are built-in type and member names from the reference tables. Resource names are strings, not bare identifiers.

| Literal | Type | Form and limits |
| --- | --- | --- |
| Unsigned integer | `uint` | A digit-starting token parsed with base autodetection: decimal, `0x`/`0X` hexadecimal, or leading-zero octal. Range: 0 through 4,294,967,295. Examples: `42`, `0xff`, `0755`. `08` is not a valid integer literal. |
| Floating point | `float` | A numeric token starting with a digit or with `-` immediately followed by a digit, classified as floating point by a leading `-`, a decimal point, or a non-hexadecimal `e`/`E`. Examples: `1.0`, `1.`, `-2`, `3e-4`. It must parse completely as a finite C `float`; a range error that rounds to zero is rejected. `.5`, `+1`, `NaN`, and `Infinity` are not float literals. |
| Boolean | `bool` | `true` or `false`. Neither `0` nor `1` is a boolean literal. |
| Symbolic enumeration | `enum` | One of the case-sensitive names in the enum registry. Every registered name denotes a single numeric value. |
| String | `String` | Double-quoted bytes, possibly empty. Raw CR and LF are not permitted. |

Strings support exactly `\\` (backslash), `\"` (double quote), `\n` (LF), `\r` (CR), and `\t` (tab). There are no Unicode, hexadecimal, octal, or NUL escapes, and no adjacent-string concatenation. For example, `"C:\\assets\\mesh.obj"` represents the path `C:\assets\mesh.obj`. Numeric literals use C library conversion after token classification; use the decimal floating-point forms above for portable scene text. An invalid numeric-looking token can fall back to identifier handling and produce a syntax or type error rather than a numeric diagnostic.

## 3. Syntax

In this EBNF, quoted text denotes a terminal, `{ X }` denotes zero or more occurrences, and `[ X ]` denotes zero or one. `type-name`, `member-name`, and the literal classes are lexical or registry productions defined in this reference. Whitespace and comments may occur between tokens.

```ebnf
body             = { statement } ;
statement        = ";" | accessor [ initializer | "=" value ] ";" ;
accessor         = "[" type-name [ string-literal ] "]" ;
initializer      = "{" [ modification { "," modification } [ "," ] ] "}" ;
modification     = member-path ( "=" value | initializer ) ;
member-path      = "." member-name { "." member-name } ;
value            = literal | accessor [ initializer ] ;
literal          = uint-literal | float-literal | bool-literal
                 | enum-literal | string-literal ;
```

An accessor opens a singleton, constructs a temporary, or addresses a named resource. A non-addressable type takes no string; an addressable type requires one. The name is a literal, not a computed value. The same type can occur on either side of an assignment when its assignment rule permits. A standalone accessor still performs its load and deferred store; it is not an empty statement.

An initializer edits the accessed value in place. Each designator starts with `.`, and multiple member steps may be chained within the braces. Nested braces can edit a selected composite member. Assignments are separated by commas rather than semicolons. `{}` and a single trailing comma are supported. Braces are not anonymous value constructors: use `.member { .field = value }` or `.member.field = value`, not `.member = { .field = value }`. Positional values such as `{ 1, 2, 3 }` are not supported.

A member path is not a standalone expression. For example, `[Type].member = value` and `[OtherType].member` are not supported as a statement and right-hand value, respectively. Use an initializer on the accessor to select its members. An accessor on the right can itself have an initializer, subject to the same rules.

The grammar describes the supported forms to author. The current context machine is laxer in a few places: it accepts redundant commas in an initializer and scans an accessor's built-in identifiers and string literals without enforcing canonical order or uniqueness (later occurrences win). Do not rely on these forms. Neither declarations, user-defined types, variables, arrays, function calls, includes, arithmetic, comparison, conditionals, nor loops are implemented by this syntax.

## 4. Static Semantics

An accessor has the type named in its brackets. For a member path, each successive name is looked up on the type of the preceding object. The last member determines the destination type. Only registered members are visible, even when the underlying renderer API or C structure has additional fields. `void` is recognized as a type name but cannot be used in an accessor. There are no variables or user-defined names other than resource keys.

For a literal assignment, the compiler requires the same source and destination type, with one exception: a `uint` may be assigned to an `enum`. There is no implicit integer-to-float conversion, so `.height = 1` is invalid if that member is a `float`; write `.height = 1.0`. There is no enum-to-`uint` conversion. All enum members share the language type `enum`; an enum family's intended values are a property of the receiving renderer field, not a separate compiler type. Use the family listed for that field, even when a token from another family or an out-of-range numeric value compiles.

For an accessor-valued assignment, use matching types. For example, `.pos = [Vec3] { .y = 1.5 }` and `.mesh = [Mesh "body"]` are well-typed. The current compiler does not enforce this rule on accessor-valued assignments: the VM copies bytes using the destination type's size. A mismatched assignment is neither a cast nor a supported conversion and may read beyond the source value. Do not rely on it compiling.

## 5. Execution Model

1. The loader validates the header and compiles the entire body before applying it. The compiler emits a constant data section and a linear instruction stream. Source text does not expose the VM instruction set or a serialized bytecode format.
2. The VM initializes a fresh compatibility scene with internal schema version `1`. This is distinct from file major version `5` and cannot be selected in scene text. The configuration defaults below apply to this fresh scene, not to whichever values happen to be set on the destination renderer. Its resource dictionaries also start empty; accessors do not resolve names against the destination host's pre-existing assets.
3. Statements execute in source order. Each accessor loads a separate temporary, keyed by type and, for named resources, its decoded string. Member designators refer to subobjects of that temporary. Assignments copy scalar or aggregate values into the destination; later writes to a member override earlier writes in the same temporary.
4. At `;`, all accessor stores for the statement run in reverse accessor order. They include stores scheduled by right-hand accessors. A later statement observes the completed stores of earlier statements. Do not treat multiple accessors for the same singleton or name as aliases: they can load different snapshots, and the final store can replace a preceding store. Edit related properties on one accessor where possible.
5. After instruction execution, the compatibility scene is converted and applied to the destination host: globals first, then meshes, textures, materials, instances, and OBJ history. This is not a transaction; a failure during host application does not promise rollback. A file with an empty body still applies the compatibility defaults for the globals when loaded.

For example:

```text
[Material "target"] = [Material "source"] { .roughness = 0.35 };
```

This loads `target`, loads and changes `source`, copies `source` into the `target` temporary, then stores `source` followed by `target`. Both end up with the new roughness; the source initializer does not make an isolated copy. To copy an existing material without changing its properties, omit the initializer.

The compiler allows 16 simultaneous syntax contexts, including accessors, assignments, member selections and initializer braces. Syntax and literal type checks happen at compile time. Resource lookup, filesystem I/O, and host conversion/application happen during execution and can fail independently of compilation.

## 6. Built-in Type Registry

| Type | Access form | Value or effect |
| --- | --- | --- |
| `void` | None | Incomplete internal type. |
| `uint` | None | Unsigned 32-bit integer literal or member. |
| `bool` | None | Boolean literal or member. |
| `float` | None | Single-precision floating-point literal or member. |
| `enum` | None | Shared enumeration literal or member type. |
| `String` | None | String literal or member; also used as the name in named accessors. |
| `RGBF` | `[RGBF]` | Zero-initialized temporary RGB color; store has no effect. |
| `Vec3` | `[Vec3]` | Zero-initialized temporary three-component vector; store has no effect. |
| `Settings` | `[Settings]` | Renderer settings. |
| `AdaptiveSamplingSettings` | `[AdaptiveSamplingSettings]` | Same host subobject as `Settings.adaptive_sampling_settings`. |
| `Camera` | `[Camera]` | Camera, lens, sensor, and output configuration. |
| `CameraThinLens` | `[CameraThinLens]` | Same host subobject as `Camera.thin_lens`. |
| `CameraLens` | `[CameraLens]` | Same host subobject as `Camera.lens`. |
| `CameraSensor` | `[CameraSensor]` | Same host subobject as `Camera.sensor`. |
| `TonemapParams` | `[TonemapParams]` | Same host subobject as `Camera.tonemap_params`. |
| `Ocean` | `[Ocean]` | Ocean and caustics configuration. |
| `Sky` | `[Sky]` | Atmosphere, sun, moon, stars, and sky rendering configuration. |
| `Cloud` | `[Cloud]` | Volumetric clouds. |
| `CloudLayer` | None | Nested value at `Cloud.low`, `Cloud.mid`, or `Cloud.top`. |
| `Fog` | `[Fog]` | Fog volume configuration. |
| `Particles` | `[Particles]` | Rain or snow particle configuration. |
| `Mesh` | `[Mesh "name"]` | Opaque handle to an imported mesh; store has no effect. |
| `Texture` | `[Texture "name-or-path"]` | Opaque handle resolved by name or loaded as a texture; store has no effect. |
| `Material` | `[Material "name"]` | Looks up or creates a named material; store updates it. |
| `Instance` | `[Instance "name"]` | Looks up or creates a named mesh instance; store updates it. |
| `WavefrontObjFile` | `[WavefrontObjFile "path"]` | Starts with default OBJ import options; store performs the import. |

`void`, the scalar types, `Mesh`, and `Texture` have no visible members. `RGBF` and `Vec3` are distinct built-in types even though both contain three floats. A bare `[RGBF];` or `[Vec3];` therefore has no persistent effect; use the temporary as a value or edit the corresponding nested member in place.

## 7. Member and Default Reference

Names below omit the leading designator dot. Defaults refer to a newly initialized compatibility object before source statements execute. A named object imported from an asset can have different values; retrieving an existing object preserves its current fields until changed. An omitted member leaves the loaded value intact, not necessarily zero. An enum default written as a suffix is interpreted with its family prefix from the [enum registry](#8-symbolic-enum-registry).

### RGBF and Vec3

| Owner | Members | Type | Standalone default |
| --- | --- | --- | --- |
| `RGBF` | `r`, `g`, `b` | `float` | `0.0` each |
| `Vec3` | `x`, `y`, `z` | `float` | `0.0` each |

### Settings

| Members | Type | Default or meaning |
| --- | --- | --- |
| `width`, `height` | `uint` | `2560`, `1440` pixels |
| `max_ray_depth` | `uint` | `4` |
| `bridge_max_num_vertices` | `uint` | `15` |
| `undersampling`, `supersampling` | `uint` | `2`, `1` |
| `adaptive_sampling_settings` | `AdaptiveSamplingSettings` | See below |
| `shading_mode` | `enum` | `SHADING_MODE`: `DEFAULT` |
| `region_x`, `region_y`, `region_width`, `region_height` | `float` | `0.0`, `0.0`, `1.0`, `1.0`; normalized render region |
| `russian_roulette_threshold`, `geometry_emission_scale` | `float` | `1.0` each |
| `first_hit_split_count` | `uint` | `1` |

### AdaptiveSamplingSettings

| Members | Type | Default or meaning |
| --- | --- | --- |
| `enable` | `bool` | `true` |
| `max_sampling_rate`, `avg_sampling_rate` | `uint` | `256`, `2` |
| `update_interval` | `uint` | `128` |
| `output_mode` | `enum` | `ADAPTIVE_SAMPLING_OUTPUT_MODE`: `BEAUTY` |

### Camera

| Members | Type | Default or meaning |
| --- | --- | --- |
| `pos`, `rotation` | `Vec3` | `(0.0, 0.0, 0.0)` each |
| `aperture_shape` | `enum` | `APERTURE`: `BLADED` |
| `aperture_blade_count` | `uint` | `7` |
| `exposure` | `float` | `0.0` |
| `shutter_speed` | `float` | `800.0`; represents the denominator in a shutter time of `1 / shutter_speed` seconds. Nonpositive values fall back to the renderer default. |
| `tonemap` | `enum` | `TONEMAP`: `AGX` |
| `use_local_error_minimization` | `bool` | `false` |
| `glow_mode` | `enum` | `GLOW_MODE`: `MONOCHROMATIC` |
| `glow_strength` | `float` | `0.05` |
| `glow_color` | `RGBF` | `(1.0, 0.3, 0.05)` |
| `dithering`, `purkinje` | `bool` | `true`, `false` |
| `purkinje_strength` | `float` | `1.0`; mix of the low-light color shift. `0.0` disables the effect, `1.0` applies the full shift for the pixel's luminance. |
| `purkinje_range_stops` | `float` | `0.0`; shifts the luminance falloff by `-4.0` to `+4.0` stops. Positive values extend the shift into brighter tones; negative values restrict it to darker shadows. |
| `purkinje_rod_lm_coupling` | `float` | `0.2`; model coefficient for rod coupling to the long- and medium-wavelength cones. |
| `purkinje_rod_s_coupling` | `float` | `0.29`; model coefficient for rod coupling to the short-wavelength cones. |
| `tonemap_params` | `TonemapParams` | See below |
| `lens_template` | `enum` | `LENS_TEMPLATE`: `PHYSICAL_G` |
| `thin_lens`, `lens`, `sensor` | `CameraThinLens`, `CameraLens`, `CameraSensor` | See below |
| `agx_custom_slope`, `agx_custom_power`, `agx_custom_saturation` | `float` | Legacy, parse-only; `1.0` each |
| `use_color_correction` | `bool` | Legacy, parse-only; `false` |
| `color_correction` | `RGBF` | Legacy, parse-only; `(0.0, 0.0, 0.0)` |
| `white_balance_red_cyan`, `white_balance_blue_yellow`, `highlights`, `shadows`, `saturation` | `float` | Legacy, parse-only; `0.0` each |
| `dynamic_range` | `float` | Legacy, parse-only; `100.0` |

Legacy camera members can be assigned in scene text, but are not transferred to the renderer or emitted by the serializer. Use the fields on `tonemap_params` for current white balance, tone, saturation, and dynamic range controls. The legacy `agx_custom_*` and `color_correction` members have no direct replacements in the grammar.

`purkinje_kappa1` and `purkinje_kappa2` are accepted as aliases for `purkinje_rod_lm_coupling` and `purkinje_rod_s_coupling`, respectively. The serializer writes only the new names. Use `purkinje_strength` and `purkinje_range_stops` for artistic adjustments.

`lens_template` selects the active lens model. `THIN_LENS` uses `thin_lens`; the physical templates use `lens`. Both parameter blocks are available in the source and kept in the compatibility camera. `sensor` and `tonemap_params` are separate blocks and do not select a lens model.

### CameraThinLens

| Members | Type | Default or meaning |
| --- | --- | --- |
| `fov` | `float` | `1.0` |
| `aperture_size` | `float` | `0.0` mm |
| `object_distance` | `float` | `1.0` m; nonpositive values fall back to the renderer default |

### CameraLens

| Members | Type | Default or meaning |
| --- | --- | --- |
| `f_stop`, `sensor_distance`, `object_distance`, `scale` | `float` | `2.0`, `40.0` mm, `10.0` m, `1.0` |
| `use_auto_focus` | `bool` | `true` |
| `allow_reflections`, `use_spectral_rendering`, `enable_diffraction` | `bool` | `false` each |

### CameraSensor

| Members | Type | Default or meaning |
| --- | --- | --- |
| `diagonal_size`, `aspect_ratio`, `iso` | `float` | `43.3` mm, 16:9 (approximately `1.7777778`), `800.0` |
| `use_aspect_ratio_from_resolution` | `bool` | `true` |
| `film_grain_strength`, `film_grain_size`, `film_grain_amplitude` | `float` | `0.0`, `10.0` micrometers, `1.0` |
| `response_model` | `enum` | `SENSOR_RESPONSE`: `IDEAL` |
| `film_thickness`, `microlens_acceptance_angle` | `float` | `1.0` and 25 degrees expressed in radians (approximately `0.4363323`) |

### TonemapParams

| Members | Type | Default or meaning |
| --- | --- | --- |
| `highlights`, `shadows`, `saturation`, `white_balance_red_cyan`, `white_balance_blue_yellow` | `float` | `0.0` each |
| `dynamic_range` | `float` | `100.0` |

### Ocean

| Members | Type | Default or meaning |
| --- | --- | --- |
| `active`, `caustics_active`, `multiscattering`, `triangle_light_contribution` | `bool` | `false` each |
| `height`, `amplitude`, `frequency`, `refractive_index` | `float` | `0.0`, `0.2`, `0.12`, `1.333` |
| `water_type` | `enum` | `JERLOV_WATER_TYPE`: `IB` |
| `caustics_ris_sample_count` | `uint` | `32` |
| `caustics_domain_scale` | `float` | `0.5` |

### Sky

| Members | Type | Default or meaning |
| --- | --- | --- |
| `geometry_offset` | `Vec3` | `(0.0, 0.1, 0.0)` |
| `azimuth`, `altitude`, `moon_azimuth`, `moon_altitude`, `moon_tex_offset` | `float` | `3.141`, `0.5`, `0.0`, `-0.5`, `0.0` |
| `sun_strength`, `base_density` | `float` | `1.0` each |
| `ozone_absorption`, `aerial_perspective` | `bool` | `true`, `false` |
| `steps`, `stars_count`, `stars_seed` | `uint` | `40`, `10000`, `0` |
| `stars_intensity`, `rayleigh_density`, `mie_density`, `ozone_density` | `float` | `1.0` each |
| `rayleigh_falloff`, `mie_falloff`, `mie_diameter`, `ground_visibility`, `ozone_layer_thickness`, `multiscattering_factor` | `float` | `8.0`, `1.7`, `2.0`, `60.0`, `15.0`, `1.0` |
| `hdri_dim`, `hdri_samples` | `uint` | `2048`, `32` |
| `constant_color` | `RGBF` | `(1.0, 1.0, 1.0)` |
| `mode` | `enum` | `SKY_MODE`: `DEFAULT` |

`HDRI` uses an environment map generated by the renderer from its sky settings. `hdri_dim` and `hdri_samples` control that generation; LumV5 has no `Sky` member for an external environment image. Use `CONSTANT_COLOR` to use `constant_color` instead of the atmospheric sky.

### Cloud

| Members | Type | Default or meaning |
| --- | --- | --- |
| `active` | `bool` | `false` |
| `low`, `mid`, `top` | `CloudLayer` | See below |
| `offset_x`, `offset_z`, `density`, `droplet_diameter` | `float` | `0.0`, `0.0`, `1.0`, `25.0` |
| `seed`, `steps`, `shadow_steps`, `octaves` | `uint` | `1`, `128`, `8`, `9` |
| `noise_shape_scale`, `noise_detail_scale`, `noise_weather_scale`, `mipmap_bias` | `float` | `1.0`, `1.0`, `1.0`, `0.0` |

### CloudLayer

| Members | Type | Default or meaning |
| --- | --- | --- |
| `active` | `bool` | `true` on each layer; also requires `Cloud.active` for clouds to be enabled |
| `height_min`, `height_max` | `float` | Low: `1.5`, `5.0`; mid: `5.5`, `6.0`; top: `7.95`, `8.0` |
| `coverage`, `coverage_min`, `type`, `type_min` | `float` | `1.0`, `0.0`, `1.0`, `0.0` on each layer |
| `wind_speed`, `wind_angle` | `float` | Low and mid: `2.5`, `0.0`; top: `1.0`, `0.0` |

### Fog

| Members | Type | Default or meaning |
| --- | --- | --- |
| `active` | `bool` | `false` |
| `density`, `droplet_diameter`, `height`, `dist` | `float` | `1.0`, `10.0`, `500.0`, `500.0` |

### Particles

| Members | Type | Default or meaning |
| --- | --- | --- |
| `active` | `bool` | `false` |
| `seed`, `count` | `uint` | `0`, `8192` |
| `type` | `enum` | `PARTICLE_TYPE`: `SNOW` |
| `fall_speed`, `wind_speed` | `float` | `1.8` m/s downward, `10.0` m/s horizontally |
| `wind_direction` | `float` | `0.0`; radians from +X toward +Z |
| `phase_diameter` | `float` | `50.0` micrometers; scattering diameter |
| `tile_size` | `float` | `10.0` m; side length of the repeated particle tile |
| `diameter`, `diameter_variation` | `float` | `10.0`, `8.0` mm; particle diameter and its maximum deviation |

### Material

| Members | Type | Default or meaning |
| --- | --- | --- |
| `base_substrate` | `enum` | `MATERIAL_BASE_SUBSTRATE`: `OPAQUE` |
| `albedo`, `emission` | `RGBF` | `(0.9, 0.9, 0.9)` and `(0.0, 0.0, 0.0)` |
| `opacity`, `emission_scale`, `roughness`, `roughness_clamp`, `refraction_index` | `float` | `0.9`, `1.0`, `0.7`, `0.25`, `1.0` |
| `emission_active`, `thin_walled`, `metallic`, `colored_transparency`, `roughness_as_smoothness`, `bidirectional_emission` | `bool` | `false` each |
| `normal_map_is_compressed` | `bool` | `true` |
| `albedo_tex`, `luminance_tex`, `roughness_tex`, `metallic_tex`, `normal_tex` | `Texture` | Unset by default; assign a named texture accessor |

### Instance

| Members | Type | Default or meaning |
| --- | --- | --- |
| `mesh` | `Mesh` | Unset by default; assign a named mesh accessor to reference imported geometry |
| `position`, `rotation` | `Vec3` | `(0.0, 0.0, 0.0)` each |
| `scale` | `Vec3` | `(1.0, 1.0, 1.0)` |

### WavefrontObjFile

| Members | Type | Default or meaning |
| --- | --- | --- |
| `name_prefix` | `String` | Unset by default; a supplied prefix qualifies imported mesh and material names |

## 8. Symbolic Enum Registry

The exact source token is the prefix in the second column concatenated with a suffix in the third, for example `LUMINARY_TONEMAP_AGX`. The numbers are the current underlying values, not separate syntax. They are listed because the serializer writes enum values as unsigned decimal integers. Prefer symbolic spelling when editing by hand. `COUNT` sentinels in the C API are not registered tokens.

| Receiving member | Token prefix | Suffix = value |
| --- | --- | --- |
| `Settings.shading_mode` | `LUMINARY_SHADING_MODE_` | `DEFAULT` = 0, `ALBEDO` = 1, `DEPTH` = 2, `NORMAL` = 3, `IDENTIFICATION` = 4, `LIGHTS` = 5 |
| `AdaptiveSamplingSettings.output_mode` | `LUMINARY_ADAPTIVE_SAMPLING_OUTPUT_MODE_` | `BEAUTY` = 0, `ERROR` = 1, `SAMPLE_DISTRIBUTION` = 2 |
| `Camera.tonemap` | `LUMINARY_TONEMAP_` | `NONE` = 0, `ACES` = 1, `REINHARD` = 2, `UNCHARTED2` = 3, `AGX` = 4, `AGX_PUNCHY` = 5 |
| `Camera.glow_mode` | `LUMINARY_GLOW_MODE_` | `NONE` = 0, `MONOCHROMATIC` = 1, `TRICHROMATIC` = 2 |
| `Camera.aperture_shape` | `LUMINARY_APERTURE_` | `ROUND` = 0, `BLADED` = 1 |
| `Ocean.water_type` | `LUMINARY_JERLOV_WATER_TYPE_` | `I` = 0, `IA` = 1, `IB` = 2, `II` = 3, `III` = 4, `1C` = 5, `3C` = 6, `5C` = 7, `7C` = 8, `9C` = 9 |
| `Sky.mode` | `LUMINARY_SKY_MODE_` | `DEFAULT` = 0, `HDRI` = 1, `CONSTANT_COLOR` = 2 |
| `Particles.type` | `LUMINARY_PARTICLE_TYPE_` | `RAIN` = 0, `SNOW` = 1 |
| `Material.base_substrate` | `LUMINARY_MATERIAL_BASE_SUBSTRATE_` | `OPAQUE` = 0, `TRANSLUCENT` = 1 |
| `Camera.lens_template` | `LUMINARY_LENS_TEMPLATE_` | `THIN_LENS` = 0, `PHYSICAL_A` = 1, `PHYSICAL_B` = 2, `PHYSICAL_C` = 3, `PHYSICAL_D` = 4, `PHYSICAL_E` = 5, `PHYSICAL_F` = 6, `PHYSICAL_G` = 7, `PHYSICAL_H` = 8, `PHYSICAL_I` = 9, `PHYSICAL_J` = 10, `PHYSICAL_K` = 11 |
| `CameraSensor.response_model` | `LUMINARY_SENSOR_RESPONSE_` | `IDEAL` = 0, `FILM` = 1, `DIGITAL` = 2 |

## 9. Asset Resolution

### Paths and Names

Relative OBJ paths and direct texture paths are resolved against the directory of the `.lum` file. Absolute paths are passed through to the host path layer. An OBJ's MTL references are resolved relative to the OBJ; MTL texture references are resolved relative to that MTL. Forward slashes in relative paths make scene text easier to move between platforms; double backslashes when writing literal backslashes.

Resource name lookup compares decoded strings byte for byte, including case and separators, regardless of filesystem case sensitivity. Meshes, materials, instances, and textures have separate name dictionaries. A name already registered in one dictionary has no effect on a lookup in another. Avoid importing assets that register the same name within a dictionary: duplicate dictionary entries are not a replacement mechanism, and lookup finds the first matching entry. Resource names are not automatically normalized as filesystem paths.

### OBJ Imports and Meshes

`[WavefrontObjFile "assets/model.obj"];` imports the OBJ at its statement-ending store. An initializer can set `name_prefix` before import. Imports read geometry and associated MTL materials and textures where present. They add one mesh for the entire OBJ, not one per `o` entry. The mesh is named after the first `o` entry, or `__LUMINARY_DEFAULT__` if the file has none. The prefix is concatenated literally to that name and to all imported material names, including the default material name `__LUMINARY_DEFAULT__`; no separator is inserted and texture keys are not prefixed.

Import before referring to a mesh or editing an imported material. In particular, allocating a mesh accessor in the *same* statement as an OBJ accessor does not make the import visible to that load: OBJ I/O is deferred to the store. A missing `[Mesh "name"]` warns and produces an invalid mesh handle; it does not search for an OBJ of that name or fix itself after a later import. Use `[Instance "name"]` with its `mesh` member to place imported geometry. There is no instance-level material override in the language: edit the named material bound to the mesh by its import instead.

### Materials and Textures

`[Material "name"]` loads an existing compatibility-scene material or creates a new one with the defaults above. A newly named material is not automatically bound to any geometry. Using the name created by the OBJ importer changes a material actually referenced by that OBJ. `Instance` behaves similarly for named instances; use distinct names to place multiple copies of a mesh.

`[Texture "name-or-path"]` first looks up the exact string in the texture dictionary. An MTL-loaded texture is registered under the path string resolved by the importer. On lookup miss, a nonempty string is interpreted as an image path relative to the scene when needed. The image load is queued asynchronously with mipmap generation, and the original decoded string is registered under the new handle. A handle can therefore exist before decoding finishes; an unavailable or unreadable image may produce a loader diagnostic and leave an invalid texture rather than a failure at the accessor itself. The same decoded string reuses the handle; different spellings of the same file need not deduplicate. A lookup miss for `[Texture ""]` warns and supplies an invalid handle instead of opening a file. There is no texture configuration block or literal `null` value.

## 10. Serialization

The host API loads `.lum` files with `luminary_host_load_lum_file`, which queues work and can return a completion promise. `luminary_host_save_as_lumV5` writes canonical LumV5 source from renderer state, rather than rewriting the original source or preserving comments. The writer emits OBJ import history first, followed by global settings, named instances, and named materials. Nested structures are written as designated initializers. The output uses decimal integers for `uint` and `enum`, `true`/`false` for booleans, and finite floats formatted with up to nine significant digits and a decimal point or exponent so they remain floats when read back. Strings use the same escape set as the tokenizer.

OBJ paths are rebased against the output file's directory where possible; OBJ files and their dependencies are not copied into the output. Mesh and texture members are written using their registered names, not embedded geometry or pixels. An invalid mesh or texture handle is omitted, and missing names for otherwise referenced resources can make saving fail. Only OBJ history, the listed globals, instances, and materials are written. Loading and saving can flatten copies, change numeric spellings, and drop parse-only fields, explicitly loaded textures that no material references, or data not represented by the writer. Moving a saved scene can require updating texture path strings separately from its rebased OBJ paths.

## 11. Diagnostics and Limits

| Stage | What to check |
| --- | --- |
| Header and source read | Exact magic line, a supported file version, readable source, no embedded NUL, and the body size limit. |
| Tokenization | Delimiters, closed double-quoted strings, recognized escape sequences, finite float literals, and numeric range. Obscure malformed tokens can be reported later as unexpected identifiers. |
| Compilation | Accessible type, required or forbidden accessor name, registered member, compatible literal, correctly closed braces and brackets, and terminating `;`. The compiler normally stops on the first semantic or syntax error. |
| Execution and host application | Import order and spelling, asset paths, decoder results, resource limits, and valid renderer values. Compilation success does not imply the assets can load or that the resulting values make sense to the renderer. |
| Save | Valid destination path, finite stored floats, and registered resource names. Save output is a standalone scene description only when its referenced assets are available. |

Examples of invalid forms to avoid:

| Source fragment | Problem |
| --- | --- |
| `[Camera "main"];` | `Camera` is not addressable. |
| `[Material];` | A material name is required. |
| `[CloudLayer] {};` | `CloudLayer` is member-only. |
| `[Camera] { .fov = 1.0 };` | `fov` belongs to `Camera.thin_lens`, not `Camera`. |
| `[Fog] { .height = 500 };` | The member requires a float, such as `500.0`. |
| `[Settings] { .width = 800; };` | Semicolons end statements, not initializer items. |
| `[Camera] { .pos = { .x = 2.0 } };` | Use `.pos { .x = 2.0 }` or assign a `[Vec3]` value. |
| `[Settings] { .width = 800 }` | The statement must end with `;`. |

If the native code is compiled with `LUMINARY_PRINT_BINARY`, it can emit an implementation-only assembly dump containing `ldg` (load), `mov` (copy), and `stg` (store) instructions and their constant data. That switch is off in the source by default. The dump is not accepted as LumV5 input.

## 12. Examples

### Renderer and Camera

This document has no external assets. It uses both member-path notation and nested initializers. Omitted fields keep their compatibility defaults.

```text
Luminary
Version 5

[Settings] {
    .width = 1920,
    .height = 1080,
    .max_ray_depth = 8,
    .adaptive_sampling_settings {
        .max_sampling_rate = 128,
        .output_mode = LUMINARY_ADAPTIVE_SAMPLING_OUTPUT_MODE_BEAUTY,
    },
};

[Camera] {
    .pos = [Vec3] { .y = 1.5, .z = -4.0 },
    .thin_lens.fov = 1.0,
    .tonemap = LUMINARY_TONEMAP_AGX,
    .tonemap_params { .saturation = 0.1 },
};

[Sky] {
    .mode = LUMINARY_SKY_MODE_CONSTANT_COLOR,
    .constant_color { .r = 0.6, .g = 0.7, .b = 0.9 },
};
```

### Imported Geometry and a Material Edit

This example assumes `assets/room.obj` has `o Room` as its first object name and uses an MTL material named `Wall`. It also requires the referenced image `assets/wall.png`.

```text
Luminary
Version 5

[WavefrontObjFile "assets/room.obj"] { .name_prefix = "room/" };

[Material "room/Wall"] {
    .albedo { .r = 0.8, .g = 0.75, .b = 0.7 },
    .albedo_tex = [Texture "assets/wall.png"],
    .roughness = 0.6,
};

[Instance "room-left"] {
    .mesh = [Mesh "room/Room"],
    .position.x = -2.0,
};

[Instance "room-right"] = [Instance "room-left"];
[Instance "room-right"] { .position.x = 2.0 };
```

Both instances use the imported mesh, and both see the edit to the imported material. The last statement changes only `room-right` because it executes after the copy has been stored.

## 13. Implementation References

| Topic | Source |
| --- | --- |
| Header validation, dispatch, and body read | [File loader](src/luminary/host/lum.c), [V5 reader](src/luminary/host/lum_v5.c) |
| Token boundaries, literals, escapes, and diagnostics | [Tokenizer](src/luminary/host/lum/lum_tokenizer.c) |
| Parser entry, compiler contexts, and statement lowering | [Parser](src/luminary/host/lum/lum_parser.c), [Compiler](src/luminary/host/lum/lum_compiler.c) |
| Type names, member metadata, enums, defaults, and conversion | [Built-in registry](src/luminary/host/lum/lum_builtins.c), [Built-in structures](src/luminary/host/lum/lum_builtins.h), [Public API structures](include/luminary/structs.h) |
| Execution, resource dispatch, and compatibility application | [VM](src/luminary/host/lum/lum_virtual_machine.c), [Accessor handlers](src/luminary/host/lum/lum_function_tables.c), [Compatibility host](src/luminary/host/lum/lum_compatibility_host.c) |
| OBJ, image, and path behavior | [Wavefront importer](src/luminary/host/wavefront.c), [Image loader](src/luminary/image.c), [Path resolution](src/luminary/path.c) |
| Canonical source output and API entry points | [Serializer](src/luminary/host/lum/lum_serializer.c), [Host API](include/luminary/host.h) |
