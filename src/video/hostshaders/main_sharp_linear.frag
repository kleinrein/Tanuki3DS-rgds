#version 330 core

in vec2 texcoord;
out vec4 fragclr;

uniform sampler2D screen;

void main() {
    ivec2 dims = textureSize(screen, 0);
    vec2 tc_scaled = texcoord * dims;
    // Only blend across a texel boundary when the output pixel covers
    // both sides. Rounding the scale up exaggerates thin edges in motion
    // at fractional fits (1.6x and 2.56x). Keep downscaling bilinear.
    vec2 scale = max(vec2(1.0), 1.0 / fwidth(tc_scaled));
    vec2 f = fract(tc_scaled);
    f = clamp(f * scale, 0, 0.5) + clamp((f - 1) * scale + 0.5, 0, 0.5);
    tc_scaled = floor(tc_scaled) + f;
    fragclr = texture(screen, tc_scaled / dims);
}
