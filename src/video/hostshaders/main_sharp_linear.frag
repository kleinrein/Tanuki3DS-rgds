#version 330 core

in vec2 texcoord;
out vec4 fragclr;
uniform sampler2D screen;
uniform vec4 footprint; // rotated source size, then output pixels per texel

void main() {
    vec2 p = texcoord * footprint.xy;
    // Keep transitions one output pixel wide around each texel boundary.
    vec2 edge = floor(p + 0.5);
    vec2 uv = edge + clamp((p - edge) * footprint.zw, -0.5, 0.5);
    fragclr = texture(screen, uv / footprint.xy);
}
