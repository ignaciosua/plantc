// plant_sim.c — Procedural 3D Plant Simulator (raylib)
// Build: make   Run: make run
// Controls: LMB=orbit Scroll=zoom SPACE=grow R=regen W=wire
#define _POSIX_C_SOURCE 199309L

#include "raylib.h"
#include "raymath.h"
#include "rlgl.h"
#include <math.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <stdbool.h>
#include <time.h>

// ─── Constants ──────────────────────────────────────────────────────────────

#define TAU            (2.0f * PI)
#define MAX_SEGMENTS   250000
#define MAX_LEAVES     600000
#define MAX_DEPTH      14
#define MAX_BRANCHES   65536
#define LEAF_TARGET_MAX 200000.0f
#define LEAF_SPREAD_MIN 0.05f
#define LEAF_SPREAD_MAX 6.00f
#define LEAF_GROUPING_MAX 2.00f
#define BRANCH_THICKNESS_MIN 0.05f
#define BRANCH_THICKNESS_MAX 3.20f
#define BRANCH_THICKNESS_BASE 0.65f
#define LEAF_BRANCH_QUOTA_EXP 0.48f
#define LEAF_BRANCH_EQUAL_SHARE_BLEND 0.30f
#define LIVE_LEAF_SPAWN_CAP_PER_FRAME 12000
#define BASE_TAPER     0.88f    // taper for trunk; outer branches use gentler taper

// GPU leaf batch sizing (also used by perf logging)
#define LEAF_BATCH_CAP   500000    // max leaves per batch
#define LEAF_VERTS_PER   12        // 4 triangles x 3 vertices per leaf (LOD may use fewer)

// GPU segment batch sizing
#define SEG_BATCH_CAP    131072    // max segments per batch
#define SEG_SLICES       6         // cylinder facets (6 = good perf/quality trade-off)

// ─── Embedded GLSL Shaders (OpenGL 3.3) ─────────────────────────────────────

// Branch vertex shader
static const char *branchVS =
    "#version 330\n"
    "in vec3 vertexPosition;\n"
    "in vec2 vertexTexCoord;\n"
    "in vec3 vertexNormal;\n"
    "in vec4 vertexColor;\n"
    "uniform mat4 mvp;\n"
    "out vec3 fragPos;\n"
    "out vec3 fragNormal;\n"
    "out vec4 fragColor;\n"
    "void main() {\n"
    "    fragPos = vertexPosition;\n"
    "    fragNormal = vertexNormal;\n"
    "    fragColor = vertexColor;\n"
    "    gl_Position = mvp * vec4(vertexPosition, 1.0);\n"
    "}\n";

// Branch fragment shader: directional light + ambient + height AO
static const char *branchFS =
    "#version 330\n"
    "in vec3 fragPos;\n"
    "in vec3 fragNormal;\n"
    "in vec4 fragColor;\n"
    "uniform vec3 sunDir;\n"
    "uniform vec3 viewPos;\n"
    "uniform float ambientStrength;\n"
    "out vec4 finalColor;\n"
    "void main() {\n"
    "    vec3 N = normalize(fragNormal);\n"
    "    float diff = max(dot(N, sunDir), 0.0);\n"
    "    float ambient = ambientStrength;\n"
    "    float heightAO = clamp(fragPos.y * 0.025, 0.0, 0.25);\n"
    "    float wrap = max(dot(N, sunDir) * 0.5 + 0.5, 0.0);\n"
    "    float light = ambient + diff * 0.50 + wrap * 0.15 + heightAO;\n"
    "    vec3 viewDir = normalize(viewPos - fragPos);\n"
    "    float spec = pow(max(dot(reflect(-sunDir, N), viewDir), 0.0), 16.0) * 0.08;\n"
    "    finalColor = vec4(fragColor.rgb * light + vec3(spec), fragColor.a);\n"
    "}\n";

// Leaf vertex shader
static const char *leafVS =
    "#version 330\n"
    "in vec3 vertexPosition;\n"
    "in vec2 vertexTexCoord;\n"
    "in vec3 vertexNormal;\n"
    "in vec4 vertexColor;\n"
    "uniform mat4 mvp;\n"
    "out vec3 fragPos;\n"
    "out vec3 fragNormal;\n"
    "out vec4 fragColor;\n"
    "void main() {\n"
    "    fragPos = vertexPosition;\n"
    "    fragNormal = vertexNormal;\n"
    "    fragColor = vertexColor;\n"
    "    gl_Position = mvp * vec4(vertexPosition, 1.0);\n"
    "}\n";

// Leaf fragment shader: two-sided lighting + SSS/translucency + rim + AO
static const char *leafFS =
    "#version 330\n"
    "in vec3 fragPos;\n"
    "in vec3 fragNormal;\n"
    "in vec4 fragColor;\n"
    "uniform vec3 sunDir;\n"
    "uniform vec3 viewPos;\n"
    "uniform float ambientStrength;\n"
    "out vec4 finalColor;\n"
    "void main() {\n"
    "    vec3 N = normalize(fragNormal);\n"
    "    vec3 viewDir = normalize(viewPos - fragPos);\n"
    "    // Two-sided diffuse: leaves lit from both sides\n"
    "    float diff = abs(dot(N, sunDir));\n"
    "    // Subsurface scattering: light passing through leaf\n"
    "    float sss = pow(max(dot(viewDir, -sunDir), 0.0), 4.0) * 0.45;\n"
    "    // Translucency: backlit leaves glow warm\n"
    "    float backlit = max(dot(-N, sunDir), 0.0) * 0.3;\n"
    "    // Height-based ambient occlusion\n"
    "    float heightAO = clamp(fragPos.y * 0.02, 0.0, 0.22);\n"
    "    // Fresnel-like rim lighting\n"
    "    float rim = pow(1.0 - abs(dot(N, viewDir)), 3.0) * 0.12;\n"
    "    // Combine\n"
    "    float ambient = ambientStrength;\n"
    "    float light = ambient + diff * 0.45 + backlit + sss + heightAO + rim;\n"
    "    // SSS adds warm tint (orange/yellow)\n"
    "    vec3 sssColor = vec3(0.15, 0.08, 0.0) * (sss + backlit);\n"
    "    vec3 litColor = fragColor.rgb * light + sssColor;\n"
    "    finalColor = vec4(litColor, fragColor.a);\n"
    "}\n";

// Shader globals
static Shader   branchShader;
static Shader   leafShader;
static int      branchSunDirLoc, branchViewPosLoc, branchAmbientLoc;
static int      leafSunDirLoc,   leafViewPosLoc,   leafAmbientLoc;
static float    sunAngle = 0.0f;  // slowly rotating sun

// BFS generation work queue
#define MAX_BRANCH_WORK  32768
#define SEG_VERTS_PER    (SEG_SLICES * 6)  // 6 slices × 2 tris × 3 verts = 36

// ─── RNG + Math helpers ────────────────────────────────────────────────────

typedef struct { unsigned int state; } Rng;
static Rng rng_create(unsigned int seed) { return (Rng){ .state = seed }; }
static float rng_next(Rng *rng) {
    rng->state += 0x6D2B79F5u;
    unsigned int t = rng->state;
    t = (t ^ (t >> 15)) * (t | 1u);
    t ^= t + (t ^ (t >> 7)) * (t | 61u);
    return (float)((t ^ (t >> 14)) >> 0) / 4294967296.0f;
}

static float smooth01(float v) {
    return (v <= 0) ? 0 : (v >= 1) ? 1 : v * v * (3 - 2 * v);
}
static float lerpf(float a, float b, float t) { return a + (b - a) * t; }
static float clampf(float v, float lo, float hi) {
    return (v < lo) ? lo : (v > hi) ? hi : v;
}
static float slider_curve(float value, float maxValue, float gamma) {
    float n = value / fmaxf(0.0001f, maxValue);
    return powf(clampf(n, 0.0f, 1.0f), gamma);
}

static Vector3 vec3_rotate_axis(Vector3 v, Vector3 axis, float angle) {
    float c = cosf(angle);
    float s = sinf(angle);
    float d = Vector3DotProduct(v, axis);
    Vector3 cross = Vector3CrossProduct(axis, v);
    return (Vector3){
        v.x * c + cross.x * s + axis.x * d * (1.0f - c),
        v.y * c + cross.y * s + axis.y * d * (1.0f - c),
        v.z * c + cross.z * s + axis.z * d * (1.0f - c),
    };
}

static Quaternion quat_from_direction(Vector3 dir) {
    Vector3 up = { 0.0f, 1.0f, 0.0f };
    float dot = Vector3DotProduct(up, dir);
    if (dot > 0.9999f) return QuaternionIdentity();
    if (dot < -0.9999f) return QuaternionFromAxisAngle((Vector3){1,0,0}, PI);
    Vector3 axis = Vector3Normalize(Vector3CrossProduct(up, dir));
    return QuaternionFromAxisAngle(axis, acosf(clampf(dot, -1.0f, 1.0f)));
}

// Perpendicular helpers
static Vector3 perp_helper(Vector3 dir) {
    return (fabsf(dir.y) > 0.88f) ? (Vector3){1,0,0} : (Vector3){0,1,0};
}
static void perp_axes(Vector3 dir, Vector3 *ax1, Vector3 *ax2) {
    *ax1 = Vector3Normalize(Vector3CrossProduct(dir, perp_helper(dir)));
    *ax2 = Vector3Normalize(Vector3CrossProduct(dir, *ax1));
}

static float wind_noise(float x, float z, float t) {
    return sinf(x*0.7f+t*1.4f)*0.45f + sinf(z*0.9f+t*1.1f)*0.30f
         + sinf((x+z)*0.4f+t*2.3f)*0.15f + sinf(x*1.3f-z*0.8f+t*3.1f)*0.10f;
}

// ─── Wind Grid ──────────────────────────────────────────────────────────────
#define WIND_GRID_SIZE  48
#define WIND_GRID_HALF  18.0f

static float windGridX[WIND_GRID_SIZE][WIND_GRID_SIZE];
static float windGridZ[WIND_GRID_SIZE][WIND_GRID_SIZE];

// ─── Frustum culling helpers ────────────────────────────────────────────────
// Lightweight behind-camera test: skip objects with dot(pos-camPos, camFwd) < margin
static Vector3 frustumCamPos;
static Vector3 frustumCamFwd;
// Defined after globals; used by update_leaves and build_and_draw_*_batch
static void update_frustum(void);
static bool frustum_visible(Vector3 pos, float margin);

static float windGustCurrent = 1.0f;

static void update_wind_grid(float elapsed) {
    windGustCurrent = 1.0f + 0.35f*sinf(elapsed*0.25f) + 0.2f*sinf(elapsed*0.63f+1.7f);
    float cs = (2.0f * WIND_GRID_HALF) / (WIND_GRID_SIZE - 1);
    for (int iz = 0; iz < WIND_GRID_SIZE; iz++) {
        float wz = -WIND_GRID_HALF + iz * cs;
        for (int ix = 0; ix < WIND_GRID_SIZE; ix++) {
            float wx = -WIND_GRID_HALF + ix * cs;
            windGridX[iz][ix] = wind_noise(wx, wz, elapsed);
            windGridZ[iz][ix] = wind_noise(wz*0.8f, wx*1.1f, elapsed + 5.0f);
        }
    }
}

static void wind_grid_sample(float wx, float wz, float *outX, float *outZ) {
    float u = (wx + WIND_GRID_HALF) / (2.0f * WIND_GRID_HALF) * (WIND_GRID_SIZE - 1);
    float v = (wz + WIND_GRID_HALF) / (2.0f * WIND_GRID_HALF) * (WIND_GRID_SIZE - 1);
    int ix = (int)u, iz = (int)v;
    if (ix < 0) ix = 0;
    if (ix >= WIND_GRID_SIZE - 1) ix = WIND_GRID_SIZE - 2;
    if (iz < 0) iz = 0;
    if (iz >= WIND_GRID_SIZE - 1) iz = WIND_GRID_SIZE - 2;
    float fx = u - ix, fz = v - iz;
    // Bilinear interpolation
    *outX = windGridX[iz][ix]*(1-fx)*(1-fz) + windGridX[iz][ix+1]*fx*(1-fz)
          + windGridX[iz+1][ix]*(1-fx)*fz   + windGridX[iz+1][ix+1]*fx*fz;
    *outZ = windGridZ[iz][ix]*(1-fx)*(1-fz) + windGridZ[iz][ix+1]*fx*(1-fz)
          + windGridZ[iz+1][ix]*(1-fx)*fz   + windGridZ[iz+1][ix+1]*fx*fz;
}

static Color hsl_to_color(float h, float s, float l, float alpha) {
    float c = (1.0f - fabsf(2.0f * l - 1.0f)) * s;
    float hp = fmodf(h * 6.0f, 6.0f);
    if (hp < 0.0f) hp += 6.0f;
    float x = c * (1.0f - fabsf(fmodf(hp, 2.0f) - 1.0f));
    float r1 = 0, g1 = 0, b1 = 0;
    if (hp < 1) { r1 = c; g1 = x; }
    else if (hp < 2) { r1 = x; g1 = c; }
    else if (hp < 3) { g1 = c; b1 = x; }
    else if (hp < 4) { g1 = x; b1 = c; }
    else if (hp < 5) { r1 = x; b1 = c; }
    else { r1 = c; b1 = x; }
    float m = l - c * 0.5f;
    return (Color){
        (unsigned char)(clampf((r1+m)*255, 0, 255)),
        (unsigned char)(clampf((g1+m)*255, 0, 255)),
        (unsigned char)(clampf((b1+m)*255, 0, 255)),
        (unsigned char)(alpha * 255),
    };
}

// ─── Data structures ────────────────────────────────────────────────────────

typedef struct {
    Vector3    start, direction;       // skeleton direction (no curvature/photo)
    float      length, radius;
    float      branchBaseRadius;       // radius at branch origin (for live taper blending)
    float      breakNoise;             // deterministic noise for live break profiles
    float      breakStubScale;         // 1=normal, (0,1)=short broken stub
    int        depth;
    float      branchT;                // 0..1 position along current branch
    float      birth, duration;
    int        parentIdx;
    float      currentGrowth;
    float      swayAmplitude, swayPhase;
    float      gravityFlex, maxGravityBend;
    Vector3    tipPosition;
    Quaternion orientation, baseOrientation;
    float      bendLoadFactor;
    Color      color;
    int        childCount;
    int        branchIdx;           // which branch this segment belongs to
    // Dynamic curvature metadata (applied at runtime scaled by settingCurvature)
    float      curvAngle1, curvAngle2;  // rotation amounts
    Vector3    curvAxis1, curvAxis2;    // rotation axes
    float      photoContrib;            // upward bias (scaled by settingPhotoTropism)
} Segment;

typedef enum { LEAF_GROWING, LEAF_ATTACHED, LEAF_FALLING, LEAF_GROUNDED } LeafState;

typedef struct {
    Vector3   localOffset, worldPos, direction;
    float     finalScale, currentScale;
    float     birth, duration;
    int       anchorIdx;
    LeafState state;
    float     age, lifespanSec;
    float     swayPhase, fallRoll;
    Vector3   velocity;
    float     fallTime, groundY;
    float     freshness;
    float     densityThreshold;  // 0..1, visible when threshold < normalised density
    int       branchIdx;         // which branch this leaf belongs to
    float     branchPos;         // 0..1 approximate position along parent branch
    float     windFlutter;       // wind-induced flutter angle (radians)
} Leaf;

// ─── Branch registry (structural sharing) ───────────────────────────────

typedef struct {
    int   parentBranch;    // index in branches[], -1 = root (trunk)
    float spawnRandom;     // the rng draw that decided this branch's existence
    float contextFactor;   // branching context modifier at spawn point
    int   depth;           // branch depth from trunk
    float spawnT;          // 0..1 position on parent branch where this branch starts
    float breakNoise;      // deterministic branch break selector
    float breakT;          // 0..1 cut position if this branch breaks
} BranchInfo;

// ─── Globals ────────────────────────────────────────────────────────────────

static Segment segments[MAX_SEGMENTS];
static int     segmentCount = 0;
static Leaf    leaves[MAX_LEAVES];
static int     leafCount = 0;

static BranchInfo branches[MAX_BRANCHES];
static int        branchCount = 0;
static bool       branchActive[MAX_BRANCHES];

static Rng     plantRng;
static float   growthAge     = 0.0f;
static float   growthSpeed   = 0.16f;
static float   windStrength  = 0.0f;
static bool    settingLeafFallEnabled = false;
static bool    settingLeafEarlyCountRamp = true;
static bool    autoGrow      = true;
static bool    wireframeMode = false;
static int     plantSeed     = 42;
static float   structureScale = 1.0f;

static float   camYaw   = 0.78f;
static float   camPitch = 0.35f;
static float   camDist  = 55.0f;
static Vector3 camTarget = { 0.0f, 10.0f, 0.0f };

static float   settingBranching   = 1.15f;
static float   settingLeafDensity = 120000.0f; // target visible leaves (0..LEAF_TARGET_MAX)

// ─── Frustum culling definitions (after globals) ────────────────────────────

static void update_frustum(void) {
    frustumCamPos = (Vector3){
        camTarget.x + camDist*cosf(camPitch)*sinf(camYaw),
        camTarget.y + camDist*sinf(camPitch),
        camTarget.z + camDist*cosf(camPitch)*cosf(camYaw)
    };
    Vector3 toTarget = Vector3Subtract(camTarget, frustumCamPos);
    float len = Vector3Length(toTarget);
    frustumCamFwd = (len > 0.001f) ? Vector3Scale(toTarget, 1.0f/len) : (Vector3){0,0,-1};
}

static inline bool frustum_visible(Vector3 pos, float margin) {
    Vector3 d = Vector3Subtract(pos, frustumCamPos);
    return (d.x*frustumCamFwd.x + d.y*frustumCamFwd.y + d.z*frustumCamFwd.z) > margin;
}

static float   settingBranchSag   = 0.22f;
static float   settingCurvature   = 0.35f;   // 0..1 how much branches curve
static float   settingPhotoTropism= 0.18f;   // tendency to grow toward light
static int     segmentBudget      = 1400;

// ─── Structure settings (live branch/leaf shaping controls) ─────────────────
static float   settingTrunkHeight   = 14.0f;  // trunk length before branching
static float   settingBranchSpread  = 0.45f;  // lateral divergence angle (0.1=columnar, 0.9=wide)
static float   settingBranchLenRatio= 0.65f;  // child branch length vs parent (0.3=compact, 1.0=reaching)
static float   settingBranchRadRatio= 0.65f;  // branch thickness control (very thin .. very thick)
static float   settingCrownShape    = 0.50f;  // 0=upright/columnar, 1=spreading/weeping
static float   settingTrunkRadius   = 0.55f;  // trunk base radius
static float   settingBranchStart   = 0.15f;  // fraction of trunk before branching (0=bush, 0.9=palm)
static float   settingLeafSize      = 1.0f;   // leaf scale multiplier
static float   settingLeafWidth     = 0.35f;  // leaf width factor relative to scale
static float   settingLeafCluster   = 1.0f;   // leaves per cluster multiplier
static float   settingLeafSpread    = 1.0f;   // radial spread of leaf clusters
static float   settingLeafGrouping  = 0.45f;  // 0=wide canopy, 2=strong segment clusters
static float   settingLeafEarly     = 0.70f;  // 0=late timeline, 1=aggressive early emergence
static float   settingLeafStart     = 0.10f;  // start position for leaves along branch (0..1)
static float   settingLeafGlobalStart = 0.00f; // global base->top leaf cutoff (0=all heights, 1=only top)
static float   settingLeafTipBias   = 0.60f;  // 0=uniform, 1=mostly near branch tips
static float   settingTrunkCurve    = 0.20f;  // trunk bend intensity
static float   settingTrunkTwist    = 0.10f;  // trunk 3D helical twist
static float   settingTrunkUpright  = 0.88f;  // 1=vertical, 0=allow sweeping trunk
static float   settingBranchCurl    = 0.60f;  // branch curvature multiplier
static float   settingBranchTwist   = 0.30f;  // branch 3D twist/wander
static float   settingGravity       = 0.55f;  // gravity strength multiplier
static float   settingRandomness    = 0.75f;  // branch angle randomness (low=formal, high=wild)
static float   settingRealism       = 0.90f;  // 0=stylized/exaggerated, 1=natural tree behavior
static float   settingTaper         = 0.84f;  // branch taper rate (how quickly branches thin)
static float   settingTrunkTaperBlend  = 0.55f;  // 0=constant trunk radius, 1=full trunk taper
static float   settingBranchTaperBlend = 0.72f;  // 0=constant branch radius, 1=full branch taper
static float   settingTrunkBreakage = 0.00f;  // 0=healthy trunk, 1=strong trunk break damage
static float   settingBranchBreakage= 0.00f;  // 0=healthy branches, 1=many broken branches
static float   settingMaxDepthF     = 12.0f;  // max branching depth (as float for slider)

// ─── Slider UI ──────────────────────────────────────────────────────────────

#define MAX_SLIDERS 64
#define SLIDER_W    190
#define SLIDER_H    12
#define PANEL_W     280
#define PANEL_PAD   10
#define SLIDER_ROW_H 22
#define SECTION_TOP_GAP 8
#define SECTION_HEADER_H 16
#define SECTION_BOTTOM_GAP 4
#define PANEL_HEADER_H 34
#define PANEL_FOOTER_H 68
#define PANEL_MIN_H 240
#define SCROLLBAR_W 8
#define BEND_SLIDER_MAX 5.0f

typedef enum {
    SLIDER_SEC_TRUNK = 0,
    SLIDER_SEC_BRANCHES,
    SLIDER_SEC_LEAVES,
    SLIDER_SEC_SIM,
    SLIDER_SEC_COUNT
} SliderSection;

typedef struct {
    const char *label;
    float      *value;
    float       minVal, maxVal;
    bool        needsRegen;  // visual hint only (false = live slider)
    SliderSection section;
} SliderDef;

static SliderDef sliders[] = {
    // ── Trunk ──
    { "Trunk Height", &settingTrunkHeight,     2.0f, 35.0f, false, SLIDER_SEC_TRUNK },
    { "Trunk Radius", &settingTrunkRadius,     0.02f, 1.5f, false, SLIDER_SEC_TRUNK },
    { "Trunk Curve",  &settingTrunkCurve,      0.0f, BEND_SLIDER_MAX, false, SLIDER_SEC_TRUNK },
    { "Trunk Twist",  &settingTrunkTwist,      0.0f, BEND_SLIDER_MAX, false, SLIDER_SEC_TRUNK },
    { "Trunk Upright",&settingTrunkUpright,    0.0f, 1.0f, false, SLIDER_SEC_TRUNK },
    { "Taper",        &settingTaper,           0.05f, 0.99f, false, SLIDER_SEC_TRUNK },
    { "Trunk Taper Blend", &settingTrunkTaperBlend,  0.00f, 1.00f, false, SLIDER_SEC_TRUNK },
    { "Trunk Break",  &settingTrunkBreakage,   0.00f, 1.00f, false, SLIDER_SEC_TRUNK },
    // ── Branches ──
    { "Branching",    &settingBranching,       0.0f, 1.5f, false, SLIDER_SEC_BRANCHES },
    { "Branch Start", &settingBranchStart,     0.0f, 0.95f, false, SLIDER_SEC_BRANCHES },
    { "Spread",       &settingBranchSpread,    0.05f, 0.95f, false, SLIDER_SEC_BRANCHES },
    { "Branch Len",   &settingBranchLenRatio,  0.15f, 1.20f, false, SLIDER_SEC_BRANCHES },
    { "Thickness",    &settingBranchRadRatio,  BRANCH_THICKNESS_MIN, BRANCH_THICKNESS_MAX, false, SLIDER_SEC_BRANCHES },
    { "Branch Taper Blend", &settingBranchTaperBlend, 0.00f, 1.00f, false, SLIDER_SEC_BRANCHES },
    { "Branch Break", &settingBranchBreakage,  0.00f, 1.00f, false, SLIDER_SEC_BRANCHES },
    { "Crown Shape",  &settingCrownShape,      0.0f, 1.0f, false, SLIDER_SEC_BRANCHES },
    { "Max Depth",    &settingMaxDepthF,       1.0f, 14.0f, false, SLIDER_SEC_BRANCHES },
    { "Curvature",    &settingCurvature,       0.0f, 1.5f, false, SLIDER_SEC_BRANCHES },
    { "Branch Curl",  &settingBranchCurl,      0.0f, BEND_SLIDER_MAX, false, SLIDER_SEC_BRANCHES },
    { "Branch Twist", &settingBranchTwist,     0.0f, BEND_SLIDER_MAX, false, SLIDER_SEC_BRANCHES },
    { "Branch Sag",   &settingBranchSag,       0.0f, 1.5f, false, SLIDER_SEC_BRANCHES },
    { "Phototropism", &settingPhotoTropism,    0.0f, 1.0f, false, SLIDER_SEC_BRANCHES },
    { "Gravity",      &settingGravity,         0.0f, 2.0f, false, SLIDER_SEC_BRANCHES },
    { "Randomness",   &settingRandomness,      0.1f, 2.0f, false, SLIDER_SEC_BRANCHES },
    // ── Leaves ──
    { "Leaf Count",   &settingLeafDensity,     0.0f, LEAF_TARGET_MAX, false, SLIDER_SEC_LEAVES },
    { "Leaf Size",    &settingLeafSize,        0.2f, 4.0f, false, SLIDER_SEC_LEAVES },
    { "Leaf Width",   &settingLeafWidth,       0.12f, 0.85f, false, SLIDER_SEC_LEAVES },
    { "Leaf Cluster", &settingLeafCluster,     0.35f, 2.6f, false, SLIDER_SEC_LEAVES },
    { "Leaf Spread",  &settingLeafSpread,      LEAF_SPREAD_MIN, LEAF_SPREAD_MAX, false, SLIDER_SEC_LEAVES },
    { "Leaf Grouping",&settingLeafGrouping,    0.00f, LEAF_GROUPING_MAX, false, SLIDER_SEC_LEAVES },
    { "Leaf Early",   &settingLeafEarly,       0.00f, 1.00f, false, SLIDER_SEC_LEAVES },
    { "Leaf Start",   &settingLeafStart,       0.00f, 0.85f, false, SLIDER_SEC_LEAVES },
    { "Leaf Global",  &settingLeafGlobalStart, 0.00f, 1.00f, false, SLIDER_SEC_LEAVES },
    { "Leaf TipBias", &settingLeafTipBias,     0.00f, 1.00f, false, SLIDER_SEC_LEAVES },
    // ── Environment / sim ──
    { "Wind",         &windStrength,           0.0f, 3.0f, false, SLIDER_SEC_SIM },
    { "Grow Speed",   &growthSpeed,            0.02f, 1.5f, false, SLIDER_SEC_SIM },
    { "Realism",      &settingRealism,         0.0f, 1.0f, false, SLIDER_SEC_SIM },
};
static const int sliderCount = sizeof(sliders)/sizeof(sliders[0]);

static int   activeSlider    = -1;   // index of slider being dragged (-1 = none)
static bool  sliderHovered   = false; // any slider hovered this frame?
static float sliderScrollY   = 0.0f;

// ─── Growth Logger ──────────────────────────────────────────────────────────

#define LOG_SNAPSHOT_INTERVAL 0.02f   // log every 2% growth
#define LOG_FILE_NAME         "plant_growth.log"
#define USER_SNAPSHOT_FILE_NAME "plant_user_snapshots.log"
#define AUTO_SNAPSHOT_FILE_NAME "plant_param_snapshots.log"

static FILE  *logFile          = NULL;
static float  logNextThreshold = 0.0f;     // next growthAge to snapshot
static float  logElapsedAtGen  = 0.0f;     // elapsed time when plant was generated
static int    logSnapshotCount = 0;
static bool   logFinalWritten  = false;
static float  logPrevSliderValues[MAX_SLIDERS]; // for detecting parameter changes

// ─── Performance ────────────────────────────────────────────────────────────

typedef struct {
    // Per-frame timing (seconds)
    double updateSegTime;      // last update_segments duration
    double updateLeafTime;     // last update_leaves duration
    double renderSegTime;      // last segment draw duration
    double renderLeafTime;     // last leaf batch + shadow duration
    double totalFrameTime;     // last full frame time
    // Accumulators for averaging
    double sumUpdateSeg, sumUpdateLeaf, sumRenderSeg, sumRenderLeaf, sumFrame;
    int    framesSinceSnapshot;
    // FPS tracking
    float  fpsMin, fpsMax;
    double fpsSum;
    int    fpsCount;
    // GPU batch stats
    int    lastBatchedLeaves;  // leaves actually drawn in GPU batch
    int    lastBatchedVerts;   // vertices uploaded to GPU
    int    lastBatchedSegs;    // segments drawn in GPU batch
    int    lastBatchedSegVerts;// segment vertices uploaded
} PerfStats;

static PerfStats perf = {0};

static void perf_reset(void) {
    memset(&perf, 0, sizeof(perf));
    perf.fpsMin = 9999.0f;
    perf.fpsMax = 0.0f;
}

static void perf_record_fps(float fps) {
    if (fps > 0.5f && fps < 10000.0f) {  // filter outliers
        if (fps < perf.fpsMin) perf.fpsMin = fps;
        if (fps > perf.fpsMax) perf.fpsMax = fps;
        perf.fpsSum += fps;
        perf.fpsCount++;
    }
}

static void perf_accumulate(void) {
    perf.sumUpdateSeg  += perf.updateSegTime;
    perf.sumUpdateLeaf += perf.updateLeafTime;
    perf.sumRenderSeg  += perf.renderSegTime;
    perf.sumRenderLeaf += perf.renderLeafTime;
    perf.sumFrame      += perf.totalFrameTime;
    perf.framesSinceSnapshot++;
}

static double get_time_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

// Estimated memory footprint
static void perf_memory_estimate(int *cpuKB, int *gpuKB) {
    *cpuKB = (int)((segmentCount * sizeof(Segment) + leafCount * sizeof(Leaf)
                   + branchCount * sizeof(BranchInfo)) / 1024);
    // Leaf mesh now includes normals (pos + normal + color per vert)
    int leafGpuBytes  = LEAF_BATCH_CAP * LEAF_VERTS_PER * (3*(int)sizeof(float)*2 + 4);
    int segGpuBytes   = SEG_BATCH_CAP * SEG_VERTS_PER * (3*(int)sizeof(float)*2 + 4);
    *gpuKB = (int)((leafGpuBytes + segGpuBytes) / 1024);
}

typedef struct {
    float minX, maxX, minY, maxY, minZ, maxZ;
    int   visibleLeaves, growingLeaves, attachedLeaves, fallingLeaves, groundedLeaves;
    int   visibleSegments, activeBranches;
    int   maxDepthReached;
    float avgLeafScale, avgLeafFreshness;
    float totalLeafArea;    // sum of scale^2 as proxy for area
    float treeHeight;       // max Y of any visible segment tip
    float canopyRadius;     // max horizontal distance from trunk
} GrowthMetrics;

// Forward declarations needed by logging (defined later after update functions)
static int   cachedActiveBranchCount = 1;
static float cachedBranchLeafQuota[MAX_BRANCHES];
static float cachedBranchLayoutWeightSum[MAX_BRANCHES];
static float cachedBranchLayoutWeightAvg[MAX_BRANCHES];
static int   cachedBranchEligibleLeaves[MAX_BRANCHES];
static int   cachedBranchAssignedLeaves[MAX_BRANCHES];
static int   cachedBranchWorkList[MAX_BRANCHES];
static float cachedBranchShareWeight[MAX_BRANCHES];
static float cachedLeafGlobalMinMetric = 0.0f;
static float cachedLeafGlobalMaxMetric = 1.0f;
static float cachedLeafGlobalCutoffMetric = -1.0e9f;
static float cachedSegPathMetric[MAX_SEGMENTS];
static float cachedSegRenderBaseRadius[MAX_SEGMENTS];
static float cachedSegRenderTipRadius[MAX_SEGMENTS];
static int   cachedLeafRecycleCursor = 0;
static inline bool leaf_is_base_candidate(const Leaf *lf);
static inline bool leaf_passes_global_filter(const Leaf *lf);
static bool leaf_visible(const Leaf *lf);

static GrowthMetrics compute_growth_metrics(void) {
    GrowthMetrics m = {0};
    m.minX = 1e9f; m.maxX = -1e9f;
    m.minY = 1e9f; m.maxY = -1e9f;
    m.minZ = 1e9f; m.maxZ = -1e9f;
    float scaleSum = 0, freshSum = 0;
    int maxD = 0;

    for (int i = 0; i < segmentCount; i++) {
        Segment *s = &segments[i];
        if (!branchActive[s->branchIdx] || s->currentGrowth < 0.01f) continue;
        m.visibleSegments++;
        if (s->depth > maxD) maxD = s->depth;
        Vector3 tp = s->tipPosition;
        if (tp.y > m.treeHeight) m.treeHeight = tp.y;
        float hd = sqrtf(tp.x*tp.x + tp.z*tp.z);
        if (hd > m.canopyRadius) m.canopyRadius = hd;
    }
    m.maxDepthReached = maxD;

    for (int i = 0; i < branchCount; i++)
        if (branchActive[i]) m.activeBranches++;

    for (int i = 0; i < leafCount; i++) {
        Leaf *lf = &leaves[i];
        if (!leaf_visible(lf) && lf->state != LEAF_FALLING && lf->state != LEAF_GROUNDED) continue;
        if (lf->currentScale < 0.001f) continue;
        m.visibleLeaves++;
        switch (lf->state) {
            case LEAF_GROWING:  m.growingLeaves++;  break;
            case LEAF_ATTACHED: m.attachedLeaves++; break;
            case LEAF_FALLING:  m.fallingLeaves++;  break;
            case LEAF_GROUNDED: m.groundedLeaves++; break;
        }
        scaleSum += lf->currentScale;
        freshSum += lf->freshness;
        m.totalLeafArea += lf->currentScale * lf->currentScale;
        Vector3 p = lf->worldPos;
        if (p.x < m.minX) m.minX = p.x;
        if (p.x > m.maxX) m.maxX = p.x;
        if (p.y < m.minY) m.minY = p.y;
        if (p.y > m.maxY) m.maxY = p.y;
        if (p.z < m.minZ) m.minZ = p.z;
        if (p.z > m.maxZ) m.maxZ = p.z;
    }
    if (m.visibleLeaves > 0) {
        m.avgLeafScale = scaleSum / m.visibleLeaves;
        m.avgLeafFreshness = freshSum / m.visibleLeaves;
    }
    return m;
}

static void log_open(void) {
    if (logFile) fclose(logFile);
    logFile = fopen(LOG_FILE_NAME, "w");
    if (!logFile) { fprintf(stderr, "WARNING: Cannot open %s for writing\n", LOG_FILE_NAME); return; }
    logNextThreshold = 0.0f;
    logSnapshotCount = 0;
    logFinalWritten  = false;
    time_t now = time(NULL);
    struct tm *t = localtime(&now);
    char timebuf[64];
    strftime(timebuf, sizeof(timebuf), "%Y-%m-%d %H:%M:%S", t);
    fprintf(logFile, "================================================================================\n");
    fprintf(logFile, "  PLANT GROWTH SIMULATION LOG\n");
    fprintf(logFile, "  Generated: %s\n", timebuf);
    fprintf(logFile, "================================================================================\n\n");
    fflush(logFile);
}

static void write_params(FILE *out, const char *indent) {
    if (!out) return;
    fprintf(out, "%sCurvature:     %.3f\n", indent, settingCurvature);
    fprintf(out, "%sLeaf Count:    %.0f\n", indent, settingLeafDensity);
    fprintf(out, "%sLeaf Fall:     %s\n", indent, settingLeafFallEnabled ? "ON" : "OFF");
    fprintf(out, "%sLeaf Early Ramp: %s\n", indent, settingLeafEarlyCountRamp ? "ON" : "OFF");
    fprintf(out, "%sTrunk Curve:   %.3f\n", indent, settingTrunkCurve);
    fprintf(out, "%sTrunk Twist:   %.3f\n", indent, settingTrunkTwist);
    fprintf(out, "%sTrunk Upright: %.3f\n", indent, settingTrunkUpright);
    fprintf(out, "%sBranch Curl:   %.3f\n", indent, settingBranchCurl);
    fprintf(out, "%sBranch Twist:  %.3f\n", indent, settingBranchTwist);
    fprintf(out, "%sBranching:     %.3f\n", indent, settingBranching);
    fprintf(out, "%sLeaf Size:     %.3f\n", indent, settingLeafSize);
    fprintf(out, "%sLeaf Width:    %.3f\n", indent, settingLeafWidth);
    fprintf(out, "%sLeaf Cluster:  %.3f\n", indent, settingLeafCluster);
    fprintf(out, "%sLeaf Spread:   %.3f\n", indent, settingLeafSpread);
    fprintf(out, "%sLeaf Grouping: %.3f\n", indent, settingLeafGrouping);
    fprintf(out, "%sLeaf Early:    %.3f\n", indent, settingLeafEarly);
    fprintf(out, "%sLeaf Start:    %.3f\n", indent, settingLeafStart);
    fprintf(out, "%sLeaf Global:   %.3f\n", indent, settingLeafGlobalStart);
    fprintf(out, "%sLeaf TipBias:  %.3f\n", indent, settingLeafTipBias);
    fprintf(out, "%sPhototropism:  %.3f\n", indent, settingPhotoTropism);
    fprintf(out, "%sBranch Sag:    %.3f\n", indent, settingBranchSag);
    fprintf(out, "%sWind Strength: %.3f\n", indent, windStrength);
    fprintf(out, "%sGrow Speed:    %.3f\n", indent, growthSpeed);
    fprintf(out, "%sTrunk Taper Blend:  %.3f\n", indent, settingTrunkTaperBlend);
    fprintf(out, "%sBranch Taper Blend: %.3f\n", indent, settingBranchTaperBlend);
    fprintf(out, "%sTrunk Break:   %.3f\n", indent, settingTrunkBreakage);
    fprintf(out, "%sBranch Break:  %.3f\n", indent, settingBranchBreakage);
}

static void write_snapshot_params(FILE *out, const char *indent) {
    if (!out) return;
    write_params(out, indent);
    fprintf(out, "%sTrunk Height:  %.3f\n", indent, settingTrunkHeight);
    fprintf(out, "%sTrunk Radius:  %.3f\n", indent, settingTrunkRadius);
    fprintf(out, "%sBranch Start:  %.3f\n", indent, settingBranchStart);
    fprintf(out, "%sSpread:        %.3f\n", indent, settingBranchSpread);
    fprintf(out, "%sBranch Len:    %.3f\n", indent, settingBranchLenRatio);
    fprintf(out, "%sThickness:     %.3f\n", indent, settingBranchRadRatio);
    fprintf(out, "%sCrown Shape:   %.3f\n", indent, settingCrownShape);
    fprintf(out, "%sMax Depth:     %.3f\n", indent, settingMaxDepthF);
    fprintf(out, "%sTaper:         %.3f\n", indent, settingTaper);
    fprintf(out, "%sGravity:       %.3f\n", indent, settingGravity);
    fprintf(out, "%sRandomness:    %.3f\n", indent, settingRandomness);
    fprintf(out, "%sRealism:      %.3f\n", indent, settingRealism);
}

static void log_params(const char *indent) {
    write_params(logFile, indent);
}

static void log_generation(float trunkLen, float trunkRadius) {
    if (!logFile) return;
    fprintf(logFile, "── GENERATION ──────────────────────────────────────────────────────────────────\n");
    fprintf(logFile, "  Seed:            %d\n", plantSeed);
    fprintf(logFile, "  Segments:        %d / %d (budget: %d)\n", segmentCount, MAX_SEGMENTS, segmentBudget);
    fprintf(logFile, "  Leaves:          %d / %d\n", leafCount, MAX_LEAVES);
    fprintf(logFile, "  Branches:        %d / %d\n", branchCount, MAX_BRANCHES);
    fprintf(logFile, "  Max Depth:       %d\n", (int)settingMaxDepthF);
    fprintf(logFile, "  Structure Scale: %.3f\n", structureScale);
    fprintf(logFile, "  Trunk Length:    %.3f\n", trunkLen);
    fprintf(logFile, "  Trunk Radius:    %.3f\n", trunkRadius);
    fprintf(logFile, "  Parameters:\n");
    log_params("    ");
    fprintf(logFile, "────────────────────────────────────────────────────────────────────────────────\n\n");

    // Depth distribution
    int depthHist[MAX_DEPTH+1] = {0};
    for (int i = 0; i < segmentCount; i++) {
        int d = segments[i].depth;
        if (d <= MAX_DEPTH) depthHist[d]++;
    }
    fprintf(logFile, "  Segment depth distribution:\n");
    for (int d = 0; d <= MAX_DEPTH; d++) {
        if (depthHist[d] > 0)
            fprintf(logFile, "    depth %d: %5d segments\n", d, depthHist[d]);
    }
    fprintf(logFile, "\n");

    // Store initial slider values for change detection
    for (int i = 0; i < sliderCount && i < MAX_SLIDERS; i++)
        logPrevSliderValues[i] = *sliders[i].value;

    fflush(logFile);
}

static void log_metrics(const GrowthMetrics *m) {
    fprintf(logFile, "  Visible: %d seg, %d leaves (%d grow, %d attach, %d fall, %d gnd)\n",
            m->visibleSegments, m->visibleLeaves, m->growingLeaves, m->attachedLeaves,
            m->fallingLeaves, m->groundedLeaves);
    fprintf(logFile, "  Branches: %d/%d active  MaxDepth: %d\n", m->activeBranches, branchCount, m->maxDepthReached);
    fprintf(logFile, "  Height: %.2f  CanopyR: %.2f\n", m->treeHeight, m->canopyRadius);
    if (m->visibleLeaves > 0) {
        fprintf(logFile, "  AABB: X[%.2f,%.2f] Y[%.2f,%.2f] Z[%.2f,%.2f]  Size: %.2fx%.2fx%.2f\n",
                m->minX, m->maxX, m->minY, m->maxY, m->minZ, m->maxZ,
                m->maxX-m->minX, m->maxY-m->minY, m->maxZ-m->minZ);
        fprintf(logFile, "  AvgScale: %.4f  Freshness: %.3f  LeafArea: %.2f\n",
                m->avgLeafScale, m->avgLeafFreshness, m->totalLeafArea);
    }
}

static void log_perf_snapshot(float fps) {
    fprintf(logFile, "  PERF: fps=%.0f", fps);
    if (perf.framesSinceSnapshot > 0) {
        int n = perf.framesSinceSnapshot;
        fprintf(logFile, "  avg_frame=%.2fms  update_seg=%.2fms  update_leaf=%.2fms",
                (perf.sumFrame/n)*1000.0, (perf.sumUpdateSeg/n)*1000.0, (perf.sumUpdateLeaf/n)*1000.0);
        fprintf(logFile, "  render_seg=%.2fms  render_leaf=%.2fms",
                (perf.sumRenderSeg/n)*1000.0, (perf.sumRenderLeaf/n)*1000.0);
    }
    fprintf(logFile, "\n");
    fprintf(logFile, "  GPU batch: %d leaves (%d verts), %d segs (%d verts)\n",
            perf.lastBatchedLeaves, perf.lastBatchedVerts, perf.lastBatchedSegs, perf.lastBatchedSegVerts);
    int cpuKB, gpuKB;
    perf_memory_estimate(&cpuKB, &gpuKB);
    fprintf(logFile, "  Memory: CPU ~%d KB  GPU ~%d KB\n", cpuKB, gpuKB);
}

static void log_growth_snapshot(float elapsed, float fps) {
    if (!logFile) return;
    GrowthMetrics m = compute_growth_metrics();
    float pct = growthAge * 100.0f;
    float realTime = elapsed - logElapsedAtGen;
    fprintf(logFile, "[GROWTH %5.1f%%]  t=%.1fs  fps=%.0f\n", pct, realTime, fps);
    log_metrics(&m);
    fprintf(logFile, "  Wind: %.3f  GrowSpeed: %.3f\n", windStrength, growthSpeed);
    log_perf_snapshot(fps);
    // Reset accumulators for next interval
    perf.sumUpdateSeg = perf.sumUpdateLeaf = perf.sumRenderSeg = perf.sumRenderLeaf = perf.sumFrame = 0;
    perf.framesSinceSnapshot = 0;
    fprintf(logFile, "\n");
    logSnapshotCount++;
    fflush(logFile);
}

typedef struct {
    int totalLeaves;
    int growingLeaves, attachedLeaves, fallingLeaves, groundedLeaves;

    int baseCandidates;
    int passGlobal;
    int passVisible;
    int passScale;
    int passFrustum;
    int passDistance;
    int drawnLeaves;

    int rejInactiveBranch;
    int rejLeafStart;
    int rejGlobal;
    int rejDensity;
    int rejTinyScale;
    int rejTinyPending;
    int rejTinyOther;
    int rejFrustum;
    int rejDistance;
    int rejBatchCap;

    int capVertsUsed;
    int capVertsLimit;

    float baseMinY;
    float baseMaxY;
    float globalMetricMin;
    float globalMetricMax;
    float globalMetricCutoff;
    int visibleReady;
    int visiblePending;
    int leavesBirthAfterMaturity;
    int leavesFinishAfterMaturity;
    float maxLeafTimelineEnd;
    int activeBranchesByDepth[3];
    int depthBase[3], depthVisible[3], depthDrawn[3];
    int heightBase[4], heightVisible[4], heightDrawn[4];
} SnapshotLeafDiag;

static int leaf_depth_bucket(const Leaf *lf) {
    if (lf->anchorIdx < 0 || lf->anchorIdx >= segmentCount) return 0;
    float dn = clampf((float)segments[lf->anchorIdx].depth / fmaxf(1.0f, settingMaxDepthF), 0.0f, 1.0f);
    int b = (int)floorf(dn * 3.0f);
    if (b < 0) b = 0;
    if (b > 2) b = 2;
    return b;
}

static int leaf_height_bucket(float y, float minY, float maxY) {
    float span = maxY - minY;
    if (span < 0.0001f) return 0;
    float t = clampf((y - minY) / span, 0.0f, 0.9999f);
    int b = (int)floorf(t * 4.0f);
    if (b < 0) b = 0;
    if (b > 3) b = 3;
    return b;
}

static SnapshotLeafDiag compute_snapshot_leaf_diag(void) {
    SnapshotLeafDiag d;
    memset(&d, 0, sizeof(d));
    d.baseMinY = 1.0e9f;
    d.baseMaxY = -1.0e9f;
    d.capVertsLimit = LEAF_BATCH_CAP * LEAF_VERTS_PER;

    for (int i = 0; i < leafCount; i++) {
        const Leaf *lf = &leaves[i];
        d.totalLeaves++;
        float endT = lf->birth + lf->duration;
        if (endT > d.maxLeafTimelineEnd) d.maxLeafTimelineEnd = endT;
        if (lf->birth > 1.0f + 0.0001f) d.leavesBirthAfterMaturity++;
        if (endT > 1.0f + 0.0001f) d.leavesFinishAfterMaturity++;
        switch (lf->state) {
            case LEAF_GROWING:  d.growingLeaves++;  break;
            case LEAF_ATTACHED: d.attachedLeaves++; break;
            case LEAF_FALLING:  d.fallingLeaves++;  break;
            case LEAF_GROUNDED: d.groundedLeaves++; break;
        }
        if (!leaf_is_base_candidate(lf)) continue;
        d.baseCandidates++;
        if (lf->worldPos.y < d.baseMinY) d.baseMinY = lf->worldPos.y;
        if (lf->worldPos.y > d.baseMaxY) d.baseMaxY = lf->worldPos.y;
    }
    if (d.baseCandidates <= 0) {
        d.baseMinY = 0.0f;
        d.baseMaxY = 1.0f;
        d.globalMetricMin = cachedLeafGlobalMinMetric;
        d.globalMetricMax = cachedLeafGlobalMaxMetric;
        d.globalMetricCutoff = cachedLeafGlobalCutoffMetric;
        return d;
    }

    d.globalMetricMin = cachedLeafGlobalMinMetric;
    d.globalMetricMax = cachedLeafGlobalMaxMetric;
    d.globalMetricCutoff = cachedLeafGlobalCutoffMetric;
    for (int bi = 0; bi < branchCount; bi++) {
        if (!branchActive[bi]) continue;
        float dn = clampf((float)branches[bi].depth / fmaxf(1.0f, settingMaxDepthF), 0.0f, 1.0f);
        int b = (int)floorf(dn * 3.0f);
        if (b < 0) b = 0;
        if (b > 2) b = 2;
        d.activeBranchesByDepth[b]++;
    }

    Vector3 camPos = frustumCamPos;
    float lodNearSq = (camDist * 0.25f) * (camDist * 0.25f);
    float lodMidSq  = (camDist * 0.5f)  * (camDist * 0.5f);
    float lodFarSq  = (camDist * 1.0f)  * (camDist * 1.0f);
    float lodCullSq = (camDist * 1.8f)  * (camDist * 1.8f);
    int vi = 0;

    for (int i = 0; i < leafCount; i++) {
        const Leaf *lf = &leaves[i];
        int b = lf->branchIdx;

        if (!leaf_is_base_candidate(lf)) {
            if (lf->state == LEAF_FALLING || lf->state == LEAF_GROUNDED) continue;
            if (b < 0 || b >= branchCount || !branchActive[b]) d.rejInactiveBranch++;
            else if (lf->branchPos < settingLeafStart) d.rejLeafStart++;
            continue;
        }

        int db = leaf_depth_bucket(lf);
        int hb = leaf_height_bucket(lf->worldPos.y, d.baseMinY, d.baseMaxY);
        d.depthBase[db]++;
        d.heightBase[hb]++;

        if (!leaf_passes_global_filter(lf)) {
            d.rejGlobal++;
            continue;
        }
        d.passGlobal++;

        if (!leaf_visible(lf)) {
            d.rejDensity++;
            continue;
        }
        d.passVisible++;
        if (growthAge + 0.0001f >= lf->birth + lf->duration) d.visibleReady++;
        else d.visiblePending++;
        d.depthVisible[db]++;
        d.heightVisible[hb]++;

        if (lf->currentScale < 0.001f) {
            d.rejTinyScale++;
            if (growthAge + 0.0001f < lf->birth + lf->duration) d.rejTinyPending++;
            else d.rejTinyOther++;
            continue;
        }
        d.passScale++;

        if (!frustum_visible(lf->worldPos, -3.0f)) {
            d.rejFrustum++;
            continue;
        }
        d.passFrustum++;

        float dx = lf->worldPos.x - camPos.x;
        float dy = lf->worldPos.y - camPos.y;
        float dz = lf->worldPos.z - camPos.z;
        float distSq = dx*dx + dy*dy + dz*dz;
        if (distSq > lodCullSq) {
            d.rejDistance++;
            continue;
        }
        d.passDistance++;

        int vertsNeeded = LEAF_VERTS_PER;
        if (distSq > lodFarSq) vertsNeeded = 3;
        else if (distSq > lodMidSq) vertsNeeded = 6;
        else if (distSq > lodNearSq) vertsNeeded = 6;
        if (vi + vertsNeeded > d.capVertsLimit) {
            d.rejBatchCap++;
            continue;
        }
        vi += vertsNeeded;
        d.drawnLeaves++;
        d.depthDrawn[db]++;
        d.heightDrawn[hb]++;
    }

    d.capVertsUsed = vi;
    return d;
}

static void write_snapshot_leaf_diag(FILE *snapshot, const SnapshotLeafDiag *d) {
    fprintf(snapshot, "  Leaf pipeline (diagnostic):\n");
    fprintf(snapshot, "    total=%d  grow=%d  attach=%d  fall=%d  gnd=%d\n",
            d->totalLeaves, d->growingLeaves, d->attachedLeaves, d->fallingLeaves, d->groundedLeaves);
    fprintf(snapshot, "    canopy_base=%d  pass_global=%d  pass_visible=%d  pass_frustum=%d  pass_dist=%d  drawn=%d\n",
            d->baseCandidates, d->passGlobal, d->passVisible, d->passFrustum, d->passDistance, d->drawnLeaves);
    fprintf(snapshot, "    reject: inactive=%d  leafStart=%d  global=%d  density=%d  tiny=%d  frustum=%d  dist=%d  batchCap=%d\n",
            d->rejInactiveBranch, d->rejLeafStart, d->rejGlobal, d->rejDensity,
            d->rejTinyScale, d->rejFrustum, d->rejDistance, d->rejBatchCap);
    fprintf(snapshot, "    tiny_reason: pending_growth=%d  other=%d\n",
            d->rejTinyPending, d->rejTinyOther);
    fprintf(snapshot, "    visible_timeline: ready=%d  pending=%d\n",
            d->visibleReady, d->visiblePending);
    fprintf(snapshot, "    batch_verts=%d/%d\n", d->capVertsUsed, d->capVertsLimit);
    fprintf(snapshot, "    global_metric min=%.3f  max=%.3f  cutoff=%.3f\n",
            d->globalMetricMin, d->globalMetricMax, d->globalMetricCutoff);
    fprintf(snapshot, "    schedule: birth>1.0=%d  finish>1.0=%d  max_leaf_end=%.3f\n",
            d->leavesBirthAfterMaturity, d->leavesFinishAfterMaturity, d->maxLeafTimelineEnd);
    fprintf(snapshot, "    active_branches(inner/mid/outer)=%d/%d/%d\n",
            d->activeBranchesByDepth[0], d->activeBranchesByDepth[1], d->activeBranchesByDepth[2]);
    if (d->activeBranchesByDepth[0] > 0 || d->activeBranchesByDepth[1] > 0 || d->activeBranchesByDepth[2] > 0) {
        float r0 = d->activeBranchesByDepth[0] > 0 ? (float)d->depthVisible[0] / d->activeBranchesByDepth[0] : 0.0f;
        float r1 = d->activeBranchesByDepth[1] > 0 ? (float)d->depthVisible[1] / d->activeBranchesByDepth[1] : 0.0f;
        float r2 = d->activeBranchesByDepth[2] > 0 ? (float)d->depthVisible[2] / d->activeBranchesByDepth[2] : 0.0f;
        fprintf(snapshot, "    visible_leaves_per_active_branch(inner/mid/outer)=%.2f/%.2f/%.2f\n", r0, r1, r2);
    }
    fprintf(snapshot, "    depth(inner/mid/outer) base=%d/%d/%d  visible=%d/%d/%d  drawn=%d/%d/%d\n",
            d->depthBase[0], d->depthBase[1], d->depthBase[2],
            d->depthVisible[0], d->depthVisible[1], d->depthVisible[2],
            d->depthDrawn[0], d->depthDrawn[1], d->depthDrawn[2]);
    fprintf(snapshot, "    height(q1..q4) base=%d/%d/%d/%d  visible=%d/%d/%d/%d  drawn=%d/%d/%d/%d\n",
            d->heightBase[0], d->heightBase[1], d->heightBase[2], d->heightBase[3],
            d->heightVisible[0], d->heightVisible[1], d->heightVisible[2], d->heightVisible[3],
            d->heightDrawn[0], d->heightDrawn[1], d->heightDrawn[2], d->heightDrawn[3]);
}

static void write_snapshot_tree_stats(FILE *snapshot, const GrowthMetrics *m) {
    float activePct = (branchCount > 0)
        ? ((float)m->activeBranches * 100.0f / (float)branchCount)
        : 0.0f;

    fprintf(snapshot, "  Tree stats:\n");
    fprintf(snapshot, "    segments total=%d/%d  visible=%d\n",
            segmentCount, MAX_SEGMENTS, m->visibleSegments);
    fprintf(snapshot, "    leaves total=%d/%d  visible=%d  states(grow/attach/fall/gnd)=%d/%d/%d/%d\n",
            leafCount, MAX_LEAVES, m->visibleLeaves,
            m->growingLeaves, m->attachedLeaves, m->fallingLeaves, m->groundedLeaves);
    fprintf(snapshot, "    branches total=%d/%d  active=%d (%.2f%%)  maxDepth=%d  sliderMaxDepth=%.2f\n",
            branchCount, MAX_BRANCHES, m->activeBranches, activePct, m->maxDepthReached, settingMaxDepthF);
    fprintf(snapshot, "    canopy height=%.2f  radius=%.2f\n", m->treeHeight, m->canopyRadius);

    if (m->visibleLeaves > 0) {
        fprintf(snapshot, "    aabb X[%.2f,%.2f] Y[%.2f,%.2f] Z[%.2f,%.2f]  size=%.2fx%.2fx%.2f\n",
                m->minX, m->maxX, m->minY, m->maxY, m->minZ, m->maxZ,
                m->maxX-m->minX, m->maxY-m->minY, m->maxZ-m->minZ);
        fprintf(snapshot, "    leaf avgScale=%.4f  avgFreshness=%.3f  areaProxy=%.2f\n",
                m->avgLeafScale, m->avgLeafFreshness, m->totalLeafArea);
    }
}

static void write_snapshot_perf_stats(FILE *snapshot, float fps) {
    float fpsMin = (perf.fpsMin < 9000.0f) ? perf.fpsMin : fps;
    float fpsMax = (perf.fpsMax > 0.0f) ? perf.fpsMax : fps;
    float fpsAvg = (perf.fpsCount > 0) ? (float)(perf.fpsSum / perf.fpsCount) : fps;

    int n = perf.framesSinceSnapshot;
    double avgFrameMs = (n > 0) ? (perf.sumFrame / n) * 1000.0 : perf.totalFrameTime * 1000.0;
    double avgUpdSegMs = (n > 0) ? (perf.sumUpdateSeg / n) * 1000.0 : perf.updateSegTime * 1000.0;
    double avgUpdLeafMs = (n > 0) ? (perf.sumUpdateLeaf / n) * 1000.0 : perf.updateLeafTime * 1000.0;
    double avgRenSegMs = (n > 0) ? (perf.sumRenderSeg / n) * 1000.0 : perf.renderSegTime * 1000.0;
    double avgRenLeafMs = (n > 0) ? (perf.sumRenderLeaf / n) * 1000.0 : perf.renderLeafTime * 1000.0;

    int cpuKB = 0, gpuKB = 0;
    perf_memory_estimate(&cpuKB, &gpuKB);

    fprintf(snapshot, "  Performance:\n");
    fprintf(snapshot, "    fps current=%.0f  min=%.0f  max=%.0f  avg=%.0f\n",
            fps, fpsMin, fpsMax, fpsAvg);
    fprintf(snapshot, "    timings(ms) frame=%.2f  update(seg/leaf)=%.2f/%.2f  render(seg/leaf)=%.2f/%.2f\n",
            avgFrameMs, avgUpdSegMs, avgUpdLeafMs, avgRenSegMs, avgRenLeafMs);
    fprintf(snapshot, "    gpu_batch leaves=%d (%d verts)  segs=%d (%d verts)\n",
            perf.lastBatchedLeaves, perf.lastBatchedVerts, perf.lastBatchedSegs, perf.lastBatchedSegVerts);
    fprintf(snapshot, "    memory cpu~%dKB  gpu~%dKB\n", cpuKB, gpuKB);
}

static void save_snapshot_to_file(const char *fileName, const char *tag, float elapsed, float fps) {
    FILE *snapshot = fopen(fileName, "a");
    if (!snapshot) {
        fprintf(stderr, "WARNING: Cannot open %s for writing\n", fileName);
        return;
    }

    time_t now = time(NULL);
    struct tm *t = localtime(&now);
    char timebuf[64];
    strftime(timebuf, sizeof(timebuf), "%Y-%m-%d %H:%M:%S", t);

    GrowthMetrics m = compute_growth_metrics();
    float simTime = elapsed - logElapsedAtGen;
    fprintf(snapshot, "────────────────────────────────────────────────────────────────────────────────\n");
    fprintf(snapshot, "[%s] %s\n", tag, timebuf);
    fprintf(snapshot, "  sim_t=%.2fs  growth=%.1f%%  fps=%.0f  seed=%d\n",
            simTime, growthAge * 100.0f, fps, plantSeed);
    fprintf(snapshot, "  visible: %d seg  %d leaves  active branches: %d/%d\n",
            m.visibleSegments, m.visibleLeaves, m.activeBranches, branchCount);
    if (branchCount > 0) {
        float activeRatio = (float)m.activeBranches / (float)branchCount;
        if (activeRatio < 0.10f) {
            fprintf(snapshot, "  note: active branch ratio is very low (%.2f%%), check Branch Start / Max Depth / Branching\n",
                    activeRatio * 100.0f);
        }
    }
    fprintf(snapshot, "  tree: height=%.2f  canopyR=%.2f\n", m.treeHeight, m.canopyRadius);
    write_snapshot_tree_stats(snapshot, &m);
    SnapshotLeafDiag diag = compute_snapshot_leaf_diag();
    write_snapshot_leaf_diag(snapshot, &diag);
    write_snapshot_perf_stats(snapshot, fps);
    fprintf(snapshot, "  Parameters:\n");
    write_snapshot_params(snapshot, "    ");
    fprintf(snapshot, "\n");
    fclose(snapshot);

    printf("%s saved to %s\n", tag, fileName);
}

static void save_manual_snapshot(float elapsed, float fps) {
    save_snapshot_to_file(USER_SNAPSHOT_FILE_NAME, "USER SNAPSHOT", elapsed, fps);
}

static void save_auto_snapshot(float elapsed, float fps) {
    save_snapshot_to_file(AUTO_SNAPSHOT_FILE_NAME, "AUTO SNAPSHOT", elapsed, fps);
}

static void log_parameter_change(const char *name, float oldVal, float newVal) {
    if (!logFile) return;
    fprintf(logFile, "[PARAM CHANGE]  growth=%.1f%%  \"%s\" %.3f -> %.3f\n\n",
            growthAge * 100.0f, name, oldVal, newVal);
    fflush(logFile);
}

static void log_check_slider_changes(void) {
    for (int i = 0; i < sliderCount && i < MAX_SLIDERS; i++) {
        float cur = *sliders[i].value;
        if (fabsf(cur - logPrevSliderValues[i]) > 0.01f) {
            log_parameter_change(sliders[i].label, logPrevSliderValues[i], cur);
            logPrevSliderValues[i] = cur;
        }
    }
}

static void log_final_summary(float elapsed, float fps) {
    if (!logFile || logFinalWritten) return;
    logFinalWritten = true;
    GrowthMetrics m = compute_growth_metrics();
    float realTime = elapsed - logElapsedAtGen;
    fprintf(logFile, "\n================================================================================\n");
    fprintf(logFile, "  FINAL SUMMARY — MATURE TREE\n");
    fprintf(logFile, "================================================================================\n");
    fprintf(logFile, "  Seed: %d\n", plantSeed);
    fprintf(logFile, "  Real time to maturity: %.1f seconds\n", realTime);
    fprintf(logFile, "  Total snapshots logged: %d\n\n", logSnapshotCount);
    log_metrics(&m);
    fprintf(logFile, "  Leaves: %d grow, %d attach, %d fall, %d gnd\n",
            m.growingLeaves, m.attachedLeaves, m.fallingLeaves, m.groundedLeaves);
    fprintf(logFile, "  Final parameters:\n");
    log_params("    ");
    fprintf(logFile, "\n  Performance summary:\n");
    fprintf(logFile, "    FPS: current=%.0f  min=%.0f  max=%.0f  avg=%.0f\n",
            fps, perf.fpsMin, perf.fpsMax, perf.fpsCount > 0 ? perf.fpsSum/perf.fpsCount : 0);
    log_perf_snapshot(fps);
    fprintf(logFile, "================================================================================\n");
    fflush(logFile);
    printf("Growth log finalized: %d snapshots written to %s\n", logSnapshotCount, LOG_FILE_NAME);
}

static void log_close(void) {
    if (logFile) { fclose(logFile); logFile = NULL; }
}

// ─── BFS branch work queue ──────────────────────────────────────────────────

typedef struct {
    Vector3 origin, direction;
    float   length, radius;
    int     depth;
    float   birthStart, growthSpan;
    int     anchorIdx, branchIdx;
} BranchWork;

static BranchWork branchWorkQueue[MAX_BRANCH_WORK];
static int        bwHead = 0, bwTail = 0;

static void bw_push(Vector3 o, Vector3 d, float l, float r, int dep,
                    float bs, float gs, int anch, int bi) {
    if (bwTail >= MAX_BRANCH_WORK) return;
    BranchWork *w = &branchWorkQueue[bwTail++];
    w->origin = o; w->direction = d; w->length = l; w->radius = r;
    w->depth = dep; w->birthStart = bs; w->growthSpan = gs;
    w->anchorIdx = anch; w->branchIdx = bi;
}

// ─── Forward declarations ───────────────────────────────────────────────────

static int  register_branch(int parentBranch, float spawnRandom, float contextFactor,
                            int depth, float spawnT);
static void update_branch_visibility(void);
static void build_branch_bfs(Vector3 origin, Vector3 dir, float length,
                             float radius, int depth, float birthStart,
                             float growthSpan, int anchorIdx, int myBranchIdx);
static void spawn_leaf(int segIdx, Vector3 pos, Vector3 dir, int depth, float birth,
                       int branchIdx, float branchPos);
static int  spawn_leaf_cluster(int segIdx, Vector3 pos, Vector3 dir,
                               int depth, float birth, int count, int branchIdx,
                               float branchPos);
static void normalize_growth_timeline(void);

// ─── Branch registry helpers ──────────────────────────────────────────

static int register_branch(int parentBranch, float spawnRandom, float contextFactor,
                           int depth, float spawnT) {
    if (branchCount >= MAX_BRANCHES) return 0;  // fallback to trunk
    int idx = branchCount++;
    branches[idx].parentBranch  = parentBranch;
    branches[idx].spawnRandom   = spawnRandom;
    branches[idx].contextFactor = contextFactor;
    branches[idx].depth         = depth;
    branches[idx].spawnT        = spawnT;
    branches[idx].breakNoise    = rng_next(&plantRng);
    branches[idx].breakT        = 0.12f + rng_next(&plantRng) * 0.84f;
    return idx;
}

static void update_branch_visibility(void) {
    int effMaxDepth = (int)settingMaxDepthF;
    int activeCount = 0;
    for (int i = 0; i < branchCount; i++) {
        if (branches[i].parentBranch < 0) {
            branchActive[i] = true;  // trunk always visible
        } else {
            bool parentOk = branchActive[branches[i].parentBranch];
            bool depthOk = branches[i].depth <= effMaxDepth;
            bool startOk = true;
            // Branch start slider mainly controls where trunk starts emitting lateral branches.
            if (branches[i].parentBranch == 0) {
                startOk = branches[i].spawnT >= settingBranchStart;
            }
            bool branchingOk = branches[i].spawnRandom < settingBranching * branches[i].contextFactor;
            branchActive[i] = parentOk && depthOk && startOk && branchingOk;
        }
        if (branchActive[i]) activeCount++;
    }
    cachedActiveBranchCount = (activeCount > 0) ? activeCount : 1;
}

static inline int leaf_generation_cluster_count(int baseCount) {
    // Pre-generate a rich canopy so runtime sliders only filter/show elements.
    int scaled = (int)lroundf((float)baseCount * 2.2f);
    if (scaled < 1) scaled = 1;
    return scaled;
}

static inline float branch_thickness_slider_scale(void) {
    float s = settingBranchRadRatio / BRANCH_THICKNESS_BASE;
    return clampf(s, 0.06f, 8.0f);
}

static inline float branch_child_radius_ratio(void) {
    // Keep default behavior around 0.65, but allow extreme thickening/thinning.
    float r = BRANCH_THICKNESS_BASE * powf(branch_thickness_slider_scale(), 0.82f);
    // Structural continuity rule: child branch cannot be thicker than its parent.
    return clampf(r, 0.06f, 1.00f);
}

static inline float realism_norm(void) {
    return clampf(settingRealism, 0.0f, 1.0f);
}

static inline float realism_shape_scale(void) {
    float r = realism_norm();
    return lerpf(1.20f, 0.45f, powf(r, 0.75f));
}

static inline float realism_twist_scale(void) {
    float r = realism_norm();
    return lerpf(1.25f, 0.40f, powf(r, 0.80f));
}

static inline float realism_size_scale(void) {
    float r = realism_norm();
    return lerpf(0.96f, 1.20f, powf(r, 0.90f));
}

static inline float trunk_length_scale_live(void) {
    float base = clampf(settingTrunkHeight / 14.0f, 0.20f, 3.00f);
    return base * realism_size_scale();
}

static inline float branch_length_scale_live(void) {
    float base = clampf(settingBranchLenRatio / 0.65f, 0.25f, 2.20f);
    return base * lerpf(0.98f, 1.12f, powf(realism_norm(), 0.85f));
}

static inline float segment_taper_blend(const Segment *s) {
    float tb = (s->depth == 0) ? settingTrunkTaperBlend : settingBranchTaperBlend;
    return clampf(tb, 0.0f, 1.0f);
}

static inline float segment_effective_radius(const Segment *s) {
    float realism = realism_norm();
    float tb = segment_taper_blend(s);
    float baseR = fmaxf(s->branchBaseRadius, 0.0001f);
    if (tb <= 0.0001f) return baseR;
    float structRatio = s->radius / baseR;
    structRatio = clampf(structRatio, 0.01f, 1.00f);
    if (s->depth == 0) {
        // Realistic trunk profile: retain mass near base, taper mostly near top.
        float tbStrong = powf(tb, lerpf(0.52f, 0.92f, realism));
        float t = clampf(s->branchT, 0.0f, 1.0f);
        float taperN = clampf((settingTaper - 0.05f) / 0.94f, 0.0f, 1.0f);
        float tipStylized = lerpf(0.50f, 0.10f, powf(taperN, 1.15f));
        float tipNatural  = lerpf(0.78f, 0.28f, powf(taperN, 1.08f));
        float tipRatio = lerpf(tipStylized, tipNatural, realism);
        float expStylized = lerpf(0.90f, 1.55f, taperN);
        float expNatural  = lerpf(1.35f, 2.60f, taperN);
        float shapeExp = lerpf(expStylized, expNatural, realism);
        float profile = powf(1.0f - t, shapeExp);
        float naturalRatio = tipRatio + (1.0f - tipRatio) * profile;
        float blended = lerpf(1.0f, naturalRatio, tbStrong);
        float maxFromStructure = clampf(structRatio * lerpf(1.45f, 1.25f, realism) + 0.02f, 0.02f, 1.0f);
        blended = fminf(blended, maxFromStructure);
        return baseR * clampf(blended, 0.01f, 1.00f);
    }
    float tbStrong = powf(tb, lerpf(0.50f, 0.74f, realism));
    float ratioExp = lerpf(0.85f, 1.75f, tbStrong);
    ratioExp *= lerpf(1.18f, 0.82f, realism);
    float shapedRatio = powf(structRatio, ratioExp);
    shapedRatio = clampf(shapedRatio, 0.01f, 1.00f);
    float finalRatio = lerpf(1.0f, shapedRatio, tbStrong);
    return baseR * finalRatio;
}

static inline bool segment_is_structurally_broken(const Segment *s) {
    if (!s) return false;
    if (s->depth == 0) {
        float dmg = clampf(settingTrunkBreakage, 0.0f, 1.0f);
        if (dmg <= 0.0001f) return false;
        float dmgE = powf(dmg, 0.72f);
        float cutStart = lerpf(1.08f, 0.06f, dmgE);
        float jitter = (s->breakNoise - 0.5f) * (0.10f + dmg * 0.20f);
        float t = clampf(s->branchT + jitter, 0.0f, 1.15f);
        bool topCut = t >= cutStart;
        bool notch = (s->branchT > 0.20f) && (s->breakNoise < dmg * (0.03f + s->branchT * 0.10f));
        return topCut || notch;
    }

    float dmg = clampf(settingBranchBreakage, 0.0f, 1.0f);
    if (dmg <= 0.0001f) return false;
    int bi = s->branchIdx;
    if (bi <= 0 || bi >= branchCount) return false;
    const BranchInfo *b = &branches[bi];
    float dmgE = powf(dmg, 0.82f);
    float chance = clampf(0.01f + dmgE * 0.78f, 0.0f, 0.90f);
    if (b->breakNoise > chance) return false;
    // Keep cuts mostly near branch tips to preserve scaffold continuity.
    float cutCap = lerpf(0.995f, 0.72f, dmgE);
    float cutFloor = lerpf(0.72f, 0.45f, dmgE);
    float cutT = clampf(fminf(b->breakT, cutCap), cutFloor, 0.995f);
    cutT += (s->breakNoise - 0.5f) * (0.03f + dmg * 0.05f);
    // Avoid cutting structural branch segments that still carry descendants.
    if (s->childCount > 0 && s->branchT < 0.96f) return false;
    return s->branchT >= cutT;
}

static inline bool segment_is_break_boundary(const Segment *s) {
    if (!segment_is_structurally_broken(s)) return false;
    if (s->parentIdx < 0 || s->parentIdx >= segmentCount) return true;
    return !segment_is_structurally_broken(&segments[s->parentIdx]);
}

static inline float segment_break_stub_scale(const Segment *s) {
    if (!segment_is_break_boundary(s)) return 1.0f;
    float dmg = (s->depth == 0) ? clampf(settingTrunkBreakage, 0.0f, 1.0f)
                                : clampf(settingBranchBreakage, 0.0f, 1.0f);
    float dmgE = powf(dmg, 0.65f);
    float stub = (s->depth == 0) ? lerpf(0.30f, 0.10f, dmgE)
                                 : lerpf(0.24f, 0.08f, dmgE);
    return clampf(stub, 0.06f, 0.35f);
}

// Convert sliders into leaf dispersion factors with a wider dynamic range:
// high spread can explode outward, high grouping can collapse into tight clusters.
static inline void leaf_dispersion_params(float *radialMul, float *axialMul, float *posJitterRange) {
    float spreadN = (settingLeafSpread - LEAF_SPREAD_MIN) /
                    fmaxf(0.0001f, (LEAF_SPREAD_MAX - LEAF_SPREAD_MIN));
    spreadN = clampf(spreadN, 0.0f, 1.0f);
    float spreadCurve = spreadN * (2.0f - spreadN);  // fast response near high values
    float radialSpreadGain = lerpf(0.20f, 5.50f, spreadCurve);
    float axialSpreadGain  = lerpf(0.15f, 2.20f, spreadCurve);

    float groupN = clampf(settingLeafGrouping / LEAF_GROUPING_MAX, 0.0f, 1.0f);
    float groupEase = groupN * groupN * (3.0f - 2.0f * groupN);
    float radialGroup = lerpf(2.80f, 0.10f, groupEase);
    float axialGroup  = lerpf(2.40f, 0.08f, groupEase);

    if (radialMul) *radialMul = radialSpreadGain * radialGroup;
    if (axialMul) *axialMul = axialSpreadGain * axialGroup;
    if (posJitterRange) {
        float jitterBase = lerpf(0.70f, 0.04f, groupEase);
        *posJitterRange = jitterBase * lerpf(0.75f, 1.30f, spreadCurve);
    }
}

// ─── Plant generation ───────────────────────────────────────────────────────

static int add_segment(Vector3 start, Vector3 direction, float length,
                       float radius, int depth, float birth, float duration,
                       int parentIdx) {
    if (segmentCount >= MAX_SEGMENTS) return -1;
    int idx = segmentCount++;
    Segment *s = &segments[idx];
    memset(s, 0, sizeof(*s));
    s->start      = start;
    s->direction   = Vector3Normalize(direction);
    s->length      = length;
    s->radius      = radius;
    s->branchBaseRadius = radius;
    s->breakNoise  = rng_next(&plantRng);
    s->breakStubScale = 1.0f;
    s->depth       = depth;
    s->birth       = birth;
    s->duration    = duration;
    s->parentIdx   = parentIdx;
    s->swayPhase   = (parentIdx >= 0)
        ? segments[parentIdx].swayPhase + (rng_next(&plantRng) - 0.5f) * 0.38f
        : rng_next(&plantRng) * TAU;
    s->swayAmplitude  = (depth == 0) ? 0.0f : (0.035f + depth*0.020f) * (0.75f + rng_next(&plantRng)*0.6f);
    s->gravityFlex    = (depth == 0) ? 0.0f : 0.14f + rng_next(&plantRng)*0.14f;
    s->maxGravityBend = (depth == 0) ? 0.0f : 0.08f + rng_next(&plantRng)*0.10f;
    s->tipPosition     = start;
    s->baseOrientation = quat_from_direction(s->direction);
    s->orientation     = s->baseOrientation;
    s->bendLoadFactor  = 0.08f;
    // SpeedTree-style bark: dark rough trunk → lighter greenish twigs
    float depthFrac = clampf((float)depth / 8.0f, 0.0f, 1.0f);
    float h = lerpf(0.07f, 0.22f, depthFrac) + (rng_next(&plantRng)-0.5f)*0.015f;
    float sat = lerpf(0.18f, 0.35f, depthFrac) + rng_next(&plantRng)*0.06f;
    float lit = lerpf(0.22f, 0.38f, depthFrac) + rng_next(&plantRng)*0.04f;
    s->color = hsl_to_color(h, sat, lit, 1.0f);
    if (parentIdx >= 0) segments[parentIdx].childCount++;
    return idx;
}

// build_branch_bfs: generates segments for ONE branch and pushes child
// branches onto the BFS work queue instead of recursing.
static void build_branch_bfs(Vector3 origin, Vector3 direction, float length,
                             float radius, int depth, float birthStart,
                             float growthSpan, int anchorIdx, int myBranchIdx) {
    int effMaxDepth = MAX_DEPTH;
    const float genCrownShape = 0.50f;  // keep generation neutral; runtime crown slider reshapes
    if (depth > effMaxDepth || segmentCount >= segmentBudget ||
        radius < 0.0008f || length < 0.01f) {
        // Always spawn a small cluster at terminal points
        if (depth > 0 && leafCount < MAX_LEAVES) {
            Vector3 tipDir = Vector3Normalize(Vector3Add(direction, (Vector3){0,0.3f,0}));
            int tc = 3 + (int)(rng_next(&plantRng) * 5);
            spawn_leaf_cluster(anchorIdx, origin, tipDir, depth, birthStart, tc, myBranchIdx, 1.0f);
        }
        return;
    }

    int nSegs = (int)(16.0f + structureScale*4.0f - depth*1.0f + rng_next(&plantRng)*6.0f);
    if (nSegs < 5) nSegs = 5;

    Vector3 curPos = origin;
    Vector3 curDir = Vector3Normalize(direction);
    float curRadius = radius;
    int prevIdx = -1, seedBursts = 0;
    int lastSegIdx = -1;
    int leafCountOnBranch = 0;

    // Generation taper is neutral; runtime taper slider is applied in rendering.
    float taper = fminf(BASE_TAPER + depth * 0.014f, 0.99f);

    // ── Curvature metadata (stored per-segment, applied dynamically) ──
    float curvPhase = rng_next(&plantRng) * TAU;
    float curvFreq  = 0.7f + rng_next(&plantRng) * 0.7f;
    Vector3 curvAx1, curvAx2;
    perp_axes(curDir, &curvAx1, &curvAx2);
    float spiralRate = (rng_next(&plantRng) - 0.5f) * 0.4f;
    float dominantBend = (rng_next(&plantRng) - 0.5f) * 0.12f;

    for (int i = 0; i < nSegs; i++) {
        if (segmentCount >= segmentBudget) break;
        float t = (float)i / fmaxf(1, (float)(nSegs - 1));

        // ── Compute curvature angles (NOT applied to curDir, stored as metadata) ──
        float curvAngle = curvPhase + t * curvFreq * TAU;
        float curvStr = (0.035f + depth * 0.022f);
        float segCurvAngle1 = sinf(curvAngle) * curvStr * 0.4f
                            + dominantBend * (0.3f + t * 0.7f);
        float segCurvAngle2 = cosf(curvAngle * 0.7f + spiralRate * (float)i) * curvStr * 0.22f;

        // ── Phototropism contribution (stored, applied dynamically) ──
        float segPhoto = (depth > 0) ? 0.01f * (1.0f - t * 0.6f) : 0.0f;

        // ── Skeleton direction: only random perturbation + structural constraints ──
        Vector3 bendAxis = {rng_next(&plantRng)-0.5f, 0, rng_next(&plantRng)-0.5f};
        float axLen = Vector3Length(bendAxis);
        if (axLen > 0.001f) {
            bendAxis = Vector3Scale(bendAxis, 1.0f/axLen);
            float rBend;
            if (depth == 0) {
                rBend = (rng_next(&plantRng)-0.5f) * 0.035f * settingRandomness;
            } else {
                rBend = (rng_next(&plantRng)-0.5f) * (0.055f + depth * 0.018f) * settingRandomness;
            }
            curDir = vec3_rotate_axis(curDir, bendAxis, rBend);
        }

        // Keep trunk mostly vertical
        if (depth == 0) {
            curDir.y += (rng_next(&plantRng)-0.47f)*0.01f;
            if (curDir.y < 0.91f) curDir.y = 0.91f;
        } else {
            // Keep a neutral crown during generation; shape is applied live in update.
            float baseMinY = lerpf(0.05f, -0.25f, genCrownShape);
            float minY = baseMinY + depth*0.02f;
            if (curDir.y < minY) curDir.y = lerpf(curDir.y, minY, 0.4f);
        }
        curDir = Vector3Normalize(curDir);

        // Periodically re-align curvature axes to follow the skeleton direction
        if (i > 0 && (i % 3 == 0)) perp_axes(curDir, &curvAx1, &curvAx2);

        float segLen = (length/nSegs)*(0.86f+rng_next(&plantRng)*0.28f);
        // For skeleton, compute next position from skeleton direction
        // (actual tip pos is recomputed dynamically in update_segments)
        Vector3 nextPos = Vector3Add(curPos, Vector3Scale(curDir, segLen));
        if (curRadius < 0.002f) break;
        float segRadius = curRadius;
        curRadius *= taper;
        float birth = birthStart + ((float)i/nSegs)*growthSpan;
        float dur = 0.11f + depth*0.03f + rng_next(&plantRng)*0.035f;
        int parentSeg = (prevIdx >= 0) ? prevIdx : anchorIdx;
        int segIdx = add_segment(curPos, curDir, segLen, segRadius, depth, birth, dur, parentSeg);
        if (segIdx < 0) break;

        // Store curvature, phototropism and branch metadata on the segment
        segments[segIdx].curvAngle1   = segCurvAngle1;
        segments[segIdx].curvAngle2   = segCurvAngle2;
        segments[segIdx].curvAxis1    = curvAx1;
        segments[segIdx].curvAxis2    = curvAx2;
        segments[segIdx].photoContrib = segPhoto;
        segments[segIdx].branchIdx    = myBranchIdx;
        segments[segIdx].branchT      = t;
        segments[segIdx].branchBaseRadius = radius;
        segments[segIdx].breakNoise   = rng_next(&plantRng);

        prevIdx = segIdx;
        lastSegIdx = segIdx;

        // Cotyledon-like startup: first visible stem segment gets two early leaves.
        if (depth == 0 && i == 0) {
            float earlyN = clampf(settingLeafEarly, 0.0f, 1.0f);
            float earlyPosPad = lerpf(0.03f, 0.0f, earlyN);
            float earlyPos = clampf(settingLeafStart + earlyPosPad, 0.0f, 1.0f);
            float earlyBirth = lerpf(0.012f, 0.002f, earlyN) +
                               rng_next(&plantRng) * lerpf(0.015f, 0.006f, earlyN);
            int startupCount = 2 + (int)lroundf(earlyN * 3.0f);
            int spawned = spawn_leaf_cluster(segIdx, nextPos, curDir, depth, earlyBirth,
                                             startupCount, myBranchIdx, earlyPos);
            leafCountOnBranch += spawned;
        }

        // Seed bursts on trunk
        if (depth == 0 && seedBursts < 3 && i >= 1 && i <= 6) {
            float earlyN = clampf(settingLeafEarly, 0.0f, 1.0f);
            float bbRaw = 0.02f + seedBursts*0.03f + rng_next(&plantRng)*0.012f;
            float bb = clampf(bbRaw * lerpf(1.0f, 0.42f, earlyN), 0.004f, 0.16f);
            int baseCount = ((seedBursts == 0) ? 5 : 4) + (int)lroundf(earlyN * 2.0f);
            float seedPosPad = lerpf(0.03f, 0.0f, earlyN);
            float seedPos = clampf(fmaxf(t, settingLeafStart + seedPosPad), 0.0f, 1.0f);
            int spawned = spawn_leaf_cluster(segIdx, nextPos, curDir, depth, bb, baseCount, myBranchIdx, seedPos);
            seedBursts++;
            leafCountOnBranch += spawned;
        }

        // ── Leaf spawning at HIGH density (filtered dynamically by threshold) ──
        float dr = (float)depth/fmaxf(1,(float)effMaxDepth);
        float tipBoost = powf(clampf(t, 0.0f, 1.0f), 0.75f);
        float depthBoost = 0.3f + dr * 0.7f;
        float trunkP = (depth==0)?0.08f:(depth==1)?0.5f:1.0f;
        // Use a high base density (1.5) so we over-generate; threshold filters at runtime
        float basePresence = 0.34f + (1.0f - t) * 0.20f;
        float lc = clampf(1.35f * depthBoost * (basePresence + tipBoost * 0.62f) * trunkP, 0, 0.98f);
        if (i > 0 && rng_next(&plantRng) < lc) {
            int cs = (int)(2 + dr*3.0f + tipBoost*2.2f + rng_next(&plantRng)*3.0f);
            if (cs < 1) cs = 1;
            int spawned = spawn_leaf_cluster(segIdx, nextPos, curDir, depth, birth+0.02f, cs, myBranchIdx, t);
            leafCountOnBranch += spawned;
        }

        // ── Child branch spawning (structural sharing: generate ALL potential) ──
        // Use max branching (1.5) to pre-generate all possible branches.
        // At runtime, update_branch_visibility() decides which are active.
        float contextF = 0.12f + depthBoost*0.55f + t*0.38f;
        float maxCC = 1.5f * contextF;  // max probability at branching=1.5
        if (depth < effMaxDepth && i > 1) {
            float branchR = rng_next(&plantRng);
            if (branchR < maxCC) {
                // Potential branch point — always generate it
                int childBranch = register_branch(myBranchIdx, branchR, contextF, depth + 1, t);
                float a = TAU*rng_next(&plantRng);
                Vector3 lat = {cosf(a),0,sinf(a)};
                // SpeedTree-style: spread angle modulated by depth + slider
                float baseSpread = settingBranchSpread;
                // Primary branches spread wider, twigs spread less
                float depthSpreadMul = (depth <= 1) ? 1.2f : (depth <= 3) ? 1.0f : 0.7f;
                float sp = baseSpread * depthSpreadMul * (0.6f + rng_next(&plantRng)*0.4f);
                sp = clampf(sp, 0.05f, 0.95f);
                Vector3 cd = Vector3Normalize(Vector3Add(Vector3Scale(curDir,1-sp), Vector3Scale(lat,sp)));
                // Neutral spawn orientation; runtime crown slider reshapes this later.
                float crownMinY = lerpf(0.25f, -0.15f, genCrownShape);
                crownMinY -= depth * 0.03f * genCrownShape;
                cd.y = fmaxf(cd.y, crownMinY);
                cd = Vector3Normalize(cd);
                // Push child branch to BFS queue — length & radius from sliders
                float lenRatio = settingBranchLenRatio * (0.75f + rng_next(&plantRng)*0.25f);
                float radRatio = branch_child_radius_ratio() * (0.82f + rng_next(&plantRng)*0.26f);
                radRatio = clampf(radRatio, 0.05f, 1.00f);
                // Primary branches get bonus length for visible scaffold
                if (depth <= 1) lenRatio *= 1.15f;
                bw_push(nextPos, cd,
                    length * lenRatio * (1-dr*0.15f),
                    segRadius * radRatio,
                    depth+1, birth+0.04f+rng_next(&plantRng)*0.06f,
                    growthSpan*(0.55f+rng_next(&plantRng)*0.25f), segIdx, childBranch);
            }
        }
        curPos = nextPos;
    }

    // ── Terminal leaf cluster: all branch tips get leaves ──
    if (depth > 0 && lastSegIdx >= 0) {
        int tipLeaves = 3 + (int)(5.0f + rng_next(&plantRng) * 5.0f);
        Vector3 tipDir = Vector3Normalize(Vector3Add(curDir, (Vector3){0, 0.2f, 0}));
        float tipBirth = birthStart + growthSpan * 0.92f;
        int spawned = spawn_leaf_cluster(lastSegIdx, curPos, tipDir, depth, tipBirth, tipLeaves, myBranchIdx, 1.0f);
        leafCountOnBranch += spawned;
    }

    // ── Coverage guarantee: sparse branches get extra leaves ──
    if (depth > 0 && leafCountOnBranch < leaf_generation_cluster_count(4) && prevIdx >= 0) {
        int extra = 4 + (int)(rng_next(&plantRng) * 4);
        float birth = birthStart + growthSpan * 0.5f;
        Vector3 midDir = Vector3Normalize(Vector3Add(curDir, (Vector3){0, 0.15f, 0}));
        spawn_leaf_cluster(prevIdx, curPos, midDir, depth, birth, extra, myBranchIdx, 0.65f);
    }
}

// ─── Leaves ─────────────────────────────────────────────────────────────────

static void spawn_leaf(int segIdx, Vector3 position, Vector3 dir, int depth, float birth,
                       int branchIdx, float branchPos) {
    if (leafCount >= MAX_LEAVES) return;
    Leaf *lf = &leaves[leafCount++];
    memset(lf, 0, sizeof(*lf));
    lf->localOffset = (segIdx >= 0) ? Vector3Subtract(position, segments[segIdx].tipPosition) : (Vector3){0};
    lf->worldPos   = position;
    lf->direction  = Vector3Normalize(dir);
    lf->finalScale = (0.08f + rng_next(&plantRng)*0.07f + depth*0.010f) * settingLeafSize;
    lf->duration   = 0.10f + rng_next(&plantRng)*0.06f;
    if (growthAge >= 0.999f && birth + lf->duration > growthAge) {
        birth = fmaxf(0.0f, growthAge - lf->duration - rng_next(&plantRng) * 0.015f);
    }
    lf->birth      = birth;
    lf->anchorIdx  = segIdx;
    lf->state      = LEAF_GROWING;
    lf->lifespanSec = 18.0f + rng_next(&plantRng)*30.0f;
    lf->swayPhase  = rng_next(&plantRng)*TAU;
    lf->fallRoll   = (rng_next(&plantRng)-0.5f)*2.0f;
    lf->freshness  = 1.0f;
    lf->densityThreshold = rng_next(&plantRng);  // random 0..1
    lf->branchIdx  = branchIdx;
    lf->branchPos  = clampf(branchPos, 0.0f, 1.0f);
}

static void recycle_leaf_slot(int leafIdx, int segIdx, Vector3 position, Vector3 dir, int depth, float birth,
                              int branchIdx, float branchPos) {
    if (leafIdx < 0 || leafIdx >= leafCount) return;
    Leaf *lf = &leaves[leafIdx];
    memset(lf, 0, sizeof(*lf));
    lf->localOffset = (segIdx >= 0) ? Vector3Subtract(position, segments[segIdx].tipPosition) : (Vector3){0};
    lf->worldPos   = position;
    lf->direction  = Vector3Normalize(dir);
    lf->finalScale = (0.08f + rng_next(&plantRng)*0.07f + depth*0.010f) * settingLeafSize;
    lf->duration   = 0.10f + rng_next(&plantRng)*0.06f;
    if (growthAge >= 0.999f && birth + lf->duration > growthAge) {
        birth = fmaxf(0.0f, growthAge - lf->duration - rng_next(&plantRng) * 0.015f);
    }
    lf->birth      = birth;
    lf->anchorIdx  = segIdx;
    lf->state      = LEAF_GROWING;
    lf->lifespanSec = 18.0f + rng_next(&plantRng)*30.0f;
    lf->swayPhase  = rng_next(&plantRng)*TAU;
    lf->fallRoll   = (rng_next(&plantRng)-0.5f)*2.0f;
    lf->freshness  = 1.0f;
    lf->densityThreshold = rng_next(&plantRng);  // random 0..1
    lf->branchIdx  = branchIdx;
    lf->branchPos  = clampf(branchPos, 0.0f, 1.0f);
}

static int spawn_leaf_cluster(int segIdx, Vector3 position, Vector3 dir,
                              int depth, float birth, int count, int branchIdx,
                              float branchPos) {
    Vector3 ad = Vector3Normalize(dir);
    float baseAngle = rng_next(&plantRng)*TAU;
    Vector3 tan, bitan;
    int targetCount = leaf_generation_cluster_count(count);
    int spawned = 0;
    float radialMul = 1.0f, axialMul = 1.0f, posJitterRange = 0.2f;
    leaf_dispersion_params(&radialMul, &axialMul, &posJitterRange);
    float segLen = (segIdx >= 0 && segIdx < segmentCount)
        ? fmaxf(0.03f, segments[segIdx].length)
        : 0.20f;
    perp_axes(ad, &tan, &bitan);
    for (int i = 0; i < targetCount && leafCount < MAX_LEAVES; i++) {
        float angle = baseAngle + (float)i*(TAU/fmaxf(1,(float)targetCount)) + (rng_next(&plantRng)-0.5f)*0.5f;
        float rs = (0.06f + rng_next(&plantRng)*0.08f) * radialMul;
        rs = clampf(rs, 0.006f, 1.80f);
        float alongSpan = segLen * axialMul;
        float along = (rng_next(&plantRng) - 0.5f) * alongSpan;
        Vector3 off = Vector3Add(
            Vector3Add(Vector3Scale(tan,cosf(angle)*rs), Vector3Scale(bitan,sinf(angle)*rs)),
            Vector3Scale(ad, along)
        );
        float ta = 0.20f + rng_next(&plantRng)*0.55f;
        Vector3 ld = Vector3Normalize(Vector3Add(Vector3Scale(ad,1-ta), Vector3Scale(Vector3Normalize(off),ta)));
        float posJitter = (rng_next(&plantRng)-0.5f) * posJitterRange;
        float leafPos = clampf(branchPos + posJitter, 0.0f, 1.0f);
        spawn_leaf(segIdx, Vector3Add(position,off), ld, depth,
                   birth+i*0.008f+rng_next(&plantRng)*0.015f, branchIdx, leafPos);
        spawned++;
    }
    return spawned;
}

// ─── Generate ───────────────────────────────────────────────────────────────

static void generate_plant(void) {
    segmentCount = 0;
    leafCount    = 0;
    branchCount  = 0;
    cachedLeafRecycleCursor = 0;
    plantRng     = rng_create((unsigned int)plantSeed);
    structureScale = 1.0f + fmaxf(0.0f, (float)MAX_DEPTH-4.0f)*0.12f;
    // Higher budget: pre-generate ALL potential branches (structural sharing)
    segmentBudget  = 100000;  // oak-scale budget
    float tl = settingTrunkHeight + rng_next(&plantRng)*4.0f;  // slider-controlled trunk
    float tr = settingTrunkRadius + rng_next(&plantRng)*0.08f;  // slider-controlled trunk radius
    // Register trunk as branch 0 (always active: parentBranch = -1)
    int trunkBranch = register_branch(-1, 0.0f, 0.0f, 0, 0.0f);
    // BFS generation: process branches breadth-first so trunk & scaffold
    // complete before deep sub-branches consume the segment budget.
    bwHead = 0; bwTail = 0;
    bw_push((Vector3){0,0,0}, (Vector3){0,1,0}, tl, tr, 0, 0, 0.7f, -1, trunkBranch);
    while (bwHead < bwTail && segmentCount < segmentBudget) {
        BranchWork w = branchWorkQueue[bwHead++];
        build_branch_bfs(w.origin, w.direction, w.length, w.radius,
                         w.depth, w.birthStart, w.growthSpan, w.anchorIdx, w.branchIdx);
    }
    normalize_growth_timeline();
    for (int i = segmentCount-1; i >= 0; i--) {
        Segment *s = &segments[i];
        s->bendLoadFactor = s->length*(0.3f + s->radius*4.2f);
        if (s->childCount > 0) s->bendLoadFactor *= (1+s->childCount*0.3f);
        s->bendLoadFactor = clampf(s->bendLoadFactor*0.13f, 0.08f, 3.6f);
    }
    // Compute initial branch visibility
    update_branch_visibility();
    printf("Plant: %d segments, %d leaves, %d branches (seed=%d)\n",
           segmentCount, leafCount, branchCount, plantSeed);
    // Log generation
    log_open();
    log_generation(tl, tr);
}

// ─── Update ─────────────────────────────────────────────────────────────────

static void update_segments(float elapsed, float dt) {
    float maturity = smooth01(growthAge);
    float realism = realism_norm();
    float realismShape = realism_shape_scale();
    float realismTwist = realism_twist_scale();
    // Depth threshold for simplified update (deep twigs skip expensive math)
    // BFS fills by level: depth 0-2 = scaffold, depth 3-4 = bulk of segments
    int simplifyDepth = 3;
    for (int i = 0; i < segmentCount; i++) {
        Segment *s = &segments[i];
        // Skip segments belonging to inactive branches
        if (!branchActive[s->branchIdx]) { s->currentGrowth = 0; s->breakStubScale = 0.0f; continue; }
        // Extra guard so Max Depth is always live even if branch metadata misses edge cases.
        if (s->depth > (int)settingMaxDepthF) { s->currentGrowth = 0; s->breakStubScale = 0.0f; continue; }
        bool selfBroken = segment_is_structurally_broken(s);
        bool selfBreakBoundary = selfBroken && segment_is_break_boundary(s);
        s->breakStubScale = selfBreakBoundary ? segment_break_stub_scale(s) : 1.0f;
        // Enforce continuity: if parent was cut/hidden, descendants must also disappear.
        if (s->parentIdx >= 0) {
            if (segment_is_structurally_broken(&segments[s->parentIdx]) ||
                segments[s->parentIdx].currentGrowth < 0.0005f) {
                s->start = segments[s->parentIdx].tipPosition;
                s->tipPosition = s->start;
                s->currentGrowth = 0;
                s->breakStubScale = 0.0f;
                continue;
            }
        }
        // Live pruning damage (trunk + branches): keep only a short boundary stub.
        if (selfBroken && !selfBreakBoundary) {
            if (s->parentIdx >= 0) s->start = segments[s->parentIdx].tipPosition;
            s->tipPosition = s->start;
            s->currentGrowth = 0;
            s->breakStubScale = 0.0f;
            continue;
        }
        // Early-exit: segment not born yet
        if (growthAge < s->birth - 0.01f) {
            if (s->parentIdx >= 0) s->start = segments[s->parentIdx].tipPosition;
            s->tipPosition = s->start;
            s->currentGrowth = 0;
            continue;
        }
        float tg = smooth01((growthAge - s->birth) / fmaxf(0.001f, s->duration));
        s->currentGrowth = lerpf(s->currentGrowth, tg, clampf(dt*8, 0, 1));
        float g = s->currentGrowth;
        float trunkLenScale = trunk_length_scale_live();
        float branchLenScale = branch_length_scale_live();
        float lenScale = (s->depth == 0) ? trunkLenScale : branchLenScale;
        float gl = fmaxf(0.0001f, s->length * g * lenScale * fmaxf(0.0f, s->breakStubScale));

        if (s->parentIdx >= 0) s->start = segments[s->parentIdx].tipPosition;

        // Fast path for deep twigs: inherit parent orientation + basic tip calc
        if (s->depth >= simplifyDepth && s->parentIdx >= 0) {
            Segment *p = &segments[s->parentIdx];
            // Lightweight orientation: parent + skeleton delta, no curvature/wind
            Quaternion lr = QuaternionMultiply(
                QuaternionInvert(quat_from_direction(p->direction)),
                s->baseOrientation);
            Quaternion orient = QuaternionMultiply(p->orientation, lr);

            // Apply a lightweight runtime curl/twist even for deep branches.
            if (s->depth > 0 && (settingBranchCurl > 0.001f || settingBranchTwist > 0.001f)) {
                float bc = slider_curve(settingBranchCurl, BEND_SLIDER_MAX, 0.58f);
                float bt = slider_curve(settingBranchTwist, BEND_SLIDER_MAX, 0.58f);
                float tFast = clampf(s->branchT, 0.0f, 1.0f);
                Vector3 ax1 = Vector3Normalize((Vector3){cosf(s->swayPhase), 0.22f, sinf(s->swayPhase)});
                Vector3 ax2 = Vector3CrossProduct(ax1, (Vector3){0,1,0});
                if (Vector3Length(ax2) < 0.001f) ax2 = (Vector3){1,0,0};
                ax2 = Vector3Normalize(ax2);
                float baseBoost = powf(1.0f - tFast, 0.55f);
                float tipBoost = powf(tFast, 1.15f);
                float bend1 = sinf(tFast*TAU*(1.10f + bt*1.95f) + s->swayPhase)
                            * (0.015f + bc*0.20f) * (0.45f + tipBoost*0.55f + baseBoost*0.20f)
                            * realismShape;
                float bend2 = cosf(tFast*TAU*(0.95f + bt*1.60f) + s->swayPhase*0.7f)
                            * (0.012f + bt*0.16f) * (0.40f + tipBoost*0.50f + baseBoost*0.18f)
                            * realismTwist;
                orient = QuaternionMultiply(orient, QuaternionFromAxisAngle(ax1, bend1));
                orient = QuaternionMultiply(orient, QuaternionFromAxisAngle(ax2, bend2));
            }

            s->orientation = QuaternionSlerp(s->orientation, orient, clampf(dt*10, 0, 1));
            s->tipPosition = Vector3Add(s->start, Vector3RotateByQuaternion((Vector3){0,gl,0}, s->orientation));
            continue;
        }

        // ── Full update for main branches (depth < simplifyDepth) ──
        Vector3 effDir = s->direction;
        float t = clampf(s->branchT, 0.0f, 1.0f);

        // Apply curvature (dynamic — scaled by settingCurvature slider)
        if (settingCurvature > 0.001f) {
            float baseCurvMul = (s->depth == 0)
                ? lerpf(0.25f, 2.80f, slider_curve(settingTrunkCurve, BEND_SLIDER_MAX, 0.72f))
                : lerpf(0.45f, 3.40f, slider_curve(settingBranchCurl, BEND_SLIDER_MAX, 0.72f));
            baseCurvMul *= realismShape;
            effDir = vec3_rotate_axis(effDir, s->curvAxis1, s->curvAngle1 * settingCurvature * baseCurvMul);
            effDir = vec3_rotate_axis(effDir, s->curvAxis2, s->curvAngle2 * settingCurvature * baseCurvMul);
        }

        // Trunk-specific 3D shaping: helical twist + wandering bend over branch length.
        if (s->depth == 0) {
            float trunkCurveN = slider_curve(settingTrunkCurve, BEND_SLIDER_MAX, 0.58f);
            float trunkTwistN = slider_curve(settingTrunkTwist, BEND_SLIDER_MAX, 0.58f);

            Vector3 up = {0,1,0};
            Vector3 radial = Vector3CrossProduct(up, effDir);
            float radialLen = Vector3Length(radial);
            if (radialLen < 0.0001f) radial = (Vector3){sinf(s->swayPhase), 0.0f, cosf(s->swayPhase)};
            radial = Vector3Normalize(radial);

            float baseProfile = powf(1.0f - t, 0.52f);
            float tipProfile = powf(t, 1.40f);
            float wanderAmp = (0.02f + 0.32f*tipProfile + 0.11f*baseProfile) * trunkCurveN * realismShape;
            float wave1 = sinf(t*TAU*(1.05f + trunkTwistN*1.15f) + s->swayPhase*1.3f);
            float wave2 = cosf(t*TAU*(0.90f + trunkTwistN*1.00f) + s->swayPhase*0.7f);
            Vector3 wanderDir = Vector3Normalize(Vector3Add(
                Vector3Scale(radial, wave1),
                Vector3Scale((Vector3){radial.z, 0.0f, -radial.x}, wave2)
            ));
            effDir = Vector3Normalize(Vector3Add(effDir, Vector3Scale(wanderDir, wanderAmp)));

            // Dedicated base bend so the first trunk segments can lean strongly.
            float baseBendGain = clampf(0.85f - 0.45f*settingTrunkUpright, 0.30f, 0.95f);
            float baseBendAngle = (0.008f + trunkCurveN*0.24f) * baseProfile * baseBendGain * realismShape;
            Vector3 baseAxis = Vector3Normalize(Vector3Add(
                radial,
                Vector3Scale((Vector3){radial.z, 0.0f, -radial.x}, 0.65f)
            ));
            effDir = vec3_rotate_axis(effDir, baseAxis, baseBendAngle);

            float twistAngle = sinf(t*TAU*(1.0f + trunkTwistN*1.8f) + s->swayPhase)
                             * (0.012f + trunkTwistN*0.32f + trunkCurveN*0.06f)
                             * realismTwist;
            effDir = vec3_rotate_axis(effDir, up, twistAngle);
        }

        // Apply phototropism (dynamic — scaled by settingPhotoTropism slider)
        if (s->depth > 0 && settingPhotoTropism > 0.001f) {
            effDir.y += s->photoContrib * settingPhotoTropism;
        }

        // Apply gravitational droop (dynamic — scaled by settingBranchSag slider)
        if (s->depth > 0) {
            float horiz = sqrtf(effDir.x*effDir.x + effDir.z*effDir.z);
            float segDroop = settingBranchSag * horiz * 0.025f * (1.0f + s->depth * 0.35f) * settingGravity;
            effDir.y -= segDroop;
        }

        // Live branch shape controls (spread + crown) applied as direction bias.
        if (s->depth > 0) {
            Vector3 radial = (Vector3){ effDir.x, 0.0f, effDir.z };
            float radialLen = Vector3Length(radial);
            if (radialLen < 0.0001f) {
                radial = (Vector3){ sinf(s->swayPhase), 0.0f, cosf(s->swayPhase) };
                radialLen = Vector3Length(radial);
            }
            radial = Vector3Scale(radial, 1.0f/fmaxf(radialLen, 0.0001f));

            // Branch-specific 3D curl/twist (same idea as trunk but lighter).
            float branchCurlN = slider_curve(settingBranchCurl, BEND_SLIDER_MAX, 0.58f);
            float branchTwistN = slider_curve(settingBranchTwist, BEND_SLIDER_MAX, 0.58f);
            Vector3 tangent = (Vector3){ radial.z, 0.0f, -radial.x };
            float baseProfile = powf(1.0f - t, 0.58f);
            float tipProfile = powf(t, 1.10f);
            float wanderAmp = (0.018f + 0.42f*tipProfile + 0.10f*baseProfile) * branchCurlN * realismShape;
            float bw1 = sinf(t*TAU*(1.15f + branchTwistN*1.60f) + s->swayPhase*1.5f);
            float bw2 = cosf(t*TAU*(0.95f + branchTwistN*1.35f) + s->swayPhase*0.8f);
            Vector3 branchWander = Vector3Normalize(Vector3Add(
                Vector3Scale(radial, bw1),
                Vector3Scale(tangent, bw2)
            ));
            effDir = Vector3Normalize(Vector3Add(effDir, Vector3Scale(branchWander, wanderAmp)));
            float twistAngle = sinf(t*TAU*(1.12f + branchTwistN*1.45f) + s->swayPhase)
                             * (0.010f + branchTwistN*0.24f + branchCurlN*0.05f)
                             * realismTwist;
            effDir = vec3_rotate_axis(effDir, radial, twistAngle);

            float spreadTarget = clampf(0.08f + settingBranchSpread*0.90f, 0.05f, 0.98f);
            float crownUp = lerpf(0.92f, 0.18f, settingCrownShape);
            crownUp -= s->depth * 0.035f * settingCrownShape;
            crownUp = clampf(crownUp, -0.35f, 0.96f);
            float crownOut = lerpf(0.18f, 1.15f, settingCrownShape);
            Vector3 crownDir = Vector3Normalize(Vector3Add(
                Vector3Scale(radial, crownOut * spreadTarget),
                (Vector3){0.0f, crownUp, 0.0f}
            ));
            float crownMix = clampf(0.08f + s->depth*0.045f, 0.08f, 0.40f);
            crownMix *= lerpf(1.08f, 0.78f, realism);
            effDir = Vector3Normalize(Vector3Lerp(effDir, crownDir, crownMix));
        } else {
            // Trunk upright control: 1 = vertical trunk, 0 = allow sweeping bonsai-like trunk.
            float trunkCurveN = slider_curve(settingTrunkCurve, BEND_SLIDER_MAX, 0.58f);
            float upMix = clampf(0.02f + settingTrunkUpright*0.96f, 0.02f, 0.98f);
            upMix = clampf(upMix + realism * 0.08f, 0.02f, 0.995f);
            float curveRelax = trunkCurveN * (1.0f - settingTrunkUpright);
            float baseLock = clampf(1.0f - 1.55f*curveRelax, 0.12f, 1.0f);
            float tLock = lerpf(baseLock, 1.0f, smooth01(t*1.25f));
            Vector3 upDir = {0.0f, 1.0f, 0.0f};
            effDir = Vector3Normalize(Vector3Lerp(effDir, upDir, upMix*tLock));
        }

        effDir = Vector3Normalize(effDir);
        Quaternion effOrient = quat_from_direction(effDir);

        // Parent-relative orientation cascade
        Quaternion orient = effOrient;
        if (s->parentIdx >= 0) {
            Segment *p = &segments[s->parentIdx];
            float ap = smooth01((g - 0.12f) / 0.88f);
            Quaternion po = p->orientation;
            Quaternion lr = QuaternionMultiply(QuaternionInvert(quat_from_direction(p->direction)), effOrient);
            orient = QuaternionSlerp(po, QuaternionMultiply(po, lr), ap);
        }

        // Extra gravity sag on orientation (load-based)
        if (s->depth > 0) {
            float dn = clampf((float)s->depth/fmaxf(1,settingMaxDepthF), 0, 1);
            float gb = settingBranchSag * settingGravity * s->gravityFlex * s->bendLoadFactor
                     * lerpf(0.06f,1.26f,powf(dn,1.6f))
                     * (0.24f+g*0.76f) * (0.25f+maturity*0.75f)
                     * lerpf(1.05f, 0.88f, realism);
            gb = clampf(gb, 0, s->maxGravityBend);
            if (gb > 1e-6f) {
                Vector3 ga = Vector3CrossProduct(effDir, (Vector3){0,-1,0});
                if (Vector3Length(ga) < 0.001f) ga = (Vector3){1,0,0};
                orient = QuaternionMultiply(orient, QuaternionFromAxisAngle(Vector3Normalize(ga), gb));
            }
        }

        // Wind sway with gusting and spatial variation
        if (s->depth > 0 && windStrength > 0.001f) {
            float windGust = 1.0f + 0.3f*sinf(elapsed*0.25f) + 0.15f*sinf(elapsed*0.63f+1.7f);
            float st = elapsed*(1.8f+s->depth*0.4f) + s->swayPhase;
            float sa = sinf(st)*s->swayAmplitude*windStrength*windGust*(0.3f+g*0.7f);
            sa += sinf(st*2.3f + s->start.x*0.5f)*s->swayAmplitude*windStrength*windGust*0.15f;
            Vector3 swAx = Vector3Normalize((Vector3){cosf(s->swayPhase),0,sinf(s->swayPhase)});
            orient = QuaternionMultiply(orient, QuaternionFromAxisAngle(swAx, sa));
        }

        s->orientation = QuaternionSlerp(s->orientation, orient, clampf(dt*12, 0, 1));
        s->tipPosition = Vector3Add(s->start, Vector3RotateByQuaternion((Vector3){0,gl,0}, s->orientation));
    }
}

static inline float leaf_span_pos(float branchPos) {
    float span = fmaxf(0.001f, 1.0f - settingLeafStart);
    return clampf((branchPos - settingLeafStart) / span, 0.0f, 1.0f);
}

static float leaf_layout_weight(float branchPos) {
    float clusterNorm = clampf((settingLeafCluster - 0.35f) / (2.6f - 0.35f), 0.0f, 1.0f);
    float clusterWeight = lerpf(0.45f, 1.0f, powf(clusterNorm, 0.60f));
    float spanPos = leaf_span_pos(branchPos);
    float coverage = 1.0f - settingLeafStart;
    // Keep tip bias expressive, but flatten it when Leaf Start is low.
    float tipPow = lerpf(0.72f, 2.25f, settingLeafTipBias);
    float tipFactor = powf(spanPos, tipPow);
    float tipMix = (0.20f + settingLeafTipBias * 0.56f) * lerpf(0.35f, 1.0f, settingLeafStart);
    float placement = lerpf(1.0f, tipFactor, tipMix);
    float baseLift = coverage * (1.0f - spanPos) * (0.16f + (1.0f - settingLeafTipBias) * 0.16f);
    return clusterWeight * (0.52f + placement * 1.06f + baseLift);
}

static void refresh_segment_path_metric(void) {
    for (int i = 0; i < segmentCount; i++) {
        Segment *s = &segments[i];
        float segLen = Vector3Distance(s->start, s->tipPosition);
        float parentPath = 0.0f;
        if (s->parentIdx >= 0 && s->parentIdx < segmentCount) {
            parentPath = cachedSegPathMetric[s->parentIdx];
        }
        cachedSegPathMetric[i] = parentPath + segLen;
    }
}

static Vector3 leaf_runtime_local_offset(const Leaf *lf) {
    float radialMul = 1.0f, axialMul = 1.0f;
    leaf_dispersion_params(&radialMul, &axialMul, NULL);
    Vector3 radial = { lf->localOffset.x, 0.0f, lf->localOffset.z };
    return (Vector3){
        radial.x * radialMul,
        lf->localOffset.y * axialMul,
        radial.z * radialMul
    };
}

static float leaf_local_path_offset(const Leaf *lf) {
    Vector3 local = leaf_runtime_local_offset(lf);
    return Vector3Length(local);
}

static float leaf_global_metric(const Leaf *lf) {
    if (lf->anchorIdx >= 0 && lf->anchorIdx < segmentCount) {
        // Topological metric: distance along the tree graph from root to this leaf.
        return cachedSegPathMetric[lf->anchorIdx] + leaf_local_path_offset(lf);
    }
    return leaf_local_path_offset(lf);
}

static inline bool leaf_is_base_candidate(const Leaf *lf) {
    int b = lf->branchIdx;
    if (b < 0 || b >= branchCount) return false;
    if (!branchActive[b]) return false;
    if (lf->anchorIdx < 0 || lf->anchorIdx >= segmentCount) return false;
    if (segment_is_structurally_broken(&segments[lf->anchorIdx])) return false;
    if (lf->state == LEAF_FALLING || lf->state == LEAF_GROUNDED) return false;
    if (lf->branchPos < settingLeafStart) return false;
    return true;
}

static inline bool leaf_is_timeline_ready(const Leaf *lf) {
    if (lf->state == LEAF_FALLING || lf->state == LEAF_GROUNDED) return true;
    if (growthAge >= 0.999f) return true;
    float earlyN = clampf(settingLeafEarly, 0.0f, 1.0f);
    // Higher "Leaf Early" increases how far ahead in timeline a leaf can become visible.
    float leadBase = lerpf(0.020f, 0.180f, earlyN);
    float leadGrow = lerpf(0.015f, 0.270f, earlyN) * (1.0f - growthAge);
    float lead = leadBase + leadGrow;
    return lf->birth <= growthAge + lead;
}

static inline bool leaf_passes_global_filter(const Leaf *lf) {
    if (settingLeafGlobalStart <= 0.0001f) return true;
    return leaf_global_metric(lf) >= cachedLeafGlobalCutoffMetric;
}

static inline bool leaf_is_distribution_candidate(const Leaf *lf) {
    return leaf_is_base_candidate(lf) &&
           leaf_passes_global_filter(lf) &&
           leaf_is_timeline_ready(lf);
}

// Keep all growth events within [0,1] so 100% growth truly shows the mature canopy.
static void normalize_growth_timeline(void) {
    float maxEnd = 1.0f;
    for (int i = 0; i < segmentCount; i++) {
        float endT = segments[i].birth + segments[i].duration;
        if (endT > maxEnd) maxEnd = endT;
    }
    for (int i = 0; i < leafCount; i++) {
        float endT = leaves[i].birth + leaves[i].duration;
        if (endT > maxEnd) maxEnd = endT;
    }
    if (maxEnd <= 1.0001f) return;

    float scale = 1.0f / maxEnd;
    for (int i = 0; i < segmentCount; i++) {
        Segment *s = &segments[i];
        s->birth = clampf(s->birth * scale, 0.0f, 1.0f);
        s->duration = fmaxf(0.001f, s->duration * scale);
    }
    for (int i = 0; i < leafCount; i++) {
        Leaf *lf = &leaves[i];
        lf->birth = clampf(lf->birth * scale, 0.0f, 1.0f);
        lf->duration = fmaxf(0.001f, lf->duration * scale);
    }
}

static void reset_leaf_distribution_cache(void) {
    for (int b = 0; b < branchCount; b++) {
        cachedBranchLeafQuota[b] = 0.0f;
        cachedBranchLayoutWeightSum[b] = 0.0f;
        cachedBranchLayoutWeightAvg[b] = 1.0f;
        cachedBranchEligibleLeaves[b] = 0;
        cachedBranchAssignedLeaves[b] = 0;
        cachedBranchShareWeight[b] = 0.0f;
    }
}

static void refresh_global_leaf_height_cutoff(void) {
    float minMetric = 1.0e9f;
    float maxMetric = -1.0e9f;
    bool found = false;
    for (int i = 0; i < leafCount; i++) {
        const Leaf *lf = &leaves[i];
        if (!leaf_is_base_candidate(lf)) continue;
        float m = leaf_global_metric(lf);
        if (m < minMetric) minMetric = m;
        if (m > maxMetric) maxMetric = m;
        found = true;
    }
    if (!found) {
        cachedLeafGlobalMinMetric = 0.0f;
        cachedLeafGlobalMaxMetric = 1.0f;
        cachedLeafGlobalCutoffMetric = -1.0e9f;
        return;
    }
    cachedLeafGlobalMinMetric = minMetric;
    cachedLeafGlobalMaxMetric = maxMetric;
    cachedLeafGlobalCutoffMetric = lerpf(minMetric, maxMetric, clampf(settingLeafGlobalStart, 0.0f, 1.0f));
}

static int collect_leaf_distribution_stats(void) {
    int totalEligible = 0;
    for (int i = 0; i < leafCount; i++) {
        const Leaf *lf = &leaves[i];
        if (!leaf_is_distribution_candidate(lf)) continue;
        int b = lf->branchIdx;
        cachedBranchEligibleLeaves[b]++;
        cachedBranchLayoutWeightSum[b] += leaf_layout_weight(lf->branchPos);
        totalEligible++;
    }
    return totalEligible;
}

static inline float leaf_early_count_ramp_multiplier(void) {
    if (!settingLeafEarlyCountRamp) return 1.0f;
    float g = clampf(growthAge, 0.0f, 1.0f);
    float earlyN = clampf(settingLeafEarly, 0.0f, 1.0f);
    // "Leaf Early" also controls how quickly the target visible leaf budget ramps up.
    float startFrac = lerpf(0.01f, 0.20f, earlyN);
    float rampExp = lerpf(3.0f, 0.50f, earlyN);
    float ramp = startFrac + (1.0f - startFrac) * powf(g, rampExp);
    return clampf(ramp, 0.0f, 1.0f);
}

static inline bool leaf_recyclable_candidate(const Leaf *lf) {
    if (lf->state == LEAF_FALLING || lf->state == LEAF_GROUNDED) return true;
    if (!leaf_is_base_candidate(lf)) return true;
    if (!leaf_passes_global_filter(lf)) return true;
    return false;
}

static int acquire_recyclable_leaf_slot(void) {
    if (leafCount <= 0) return -1;
    for (int i = 0; i < leafCount; i++) {
        int idx = cachedLeafRecycleCursor++;
        if (cachedLeafRecycleCursor >= leafCount) cachedLeafRecycleCursor = 0;
        if (leaf_recyclable_candidate(&leaves[idx])) return idx;
    }
    return -1;
}

static void spawn_runtime_leaf_deficit(int deficit) {
    if (deficit <= 0 || segmentCount <= 0 || branchCount <= 0) return;
    int targetBudget = deficit;
    if (targetBudget > LIVE_LEAF_SPAWN_CAP_PER_FRAME) targetBudget = LIVE_LEAF_SPAWN_CAP_PER_FRAME;
    int room = MAX_LEAVES - leafCount;
    if (room < 0) room = 0;
    int newSpawnBudget = targetBudget;
    if (newSpawnBudget > room) newSpawnBudget = room;
    int recycleBudget = targetBudget - newSpawnBudget;
    if (newSpawnBudget <= 0 && recycleBudget <= 0) return;

    int spawnedNew = 0;
    int spawnedRecycled = 0;
    int attempts = 0;
    int maxAttempts = targetBudget * 48;
    bool sparseCanopy = (cachedActiveBranchCount <= 80);
    float radialMul = 1.0f, axialMul = 1.0f, posJitterRange = 0.2f;
    leaf_dispersion_params(&radialMul, &axialMul, &posJitterRange);
    while ((spawnedNew + spawnedRecycled) < targetBudget && attempts < maxAttempts) {
        attempts++;
        int si = (int)(rng_next(&plantRng) * (float)segmentCount);
        if (si < 0 || si >= segmentCount) continue;
        Segment *s = &segments[si];
        if (!sparseCanopy && s->depth <= 0) continue;
        if (s->branchIdx < 0 || s->branchIdx >= branchCount) continue;
        if (!branchActive[s->branchIdx]) continue;
        if (segment_is_structurally_broken(s)) continue;
        if (s->currentGrowth < 0.15f) continue;
        if (settingLeafGlobalStart > 0.0001f) {
            float segMetric = cachedSegPathMetric[si];
            if (segMetric < cachedLeafGlobalCutoffMetric) continue;
        }

        float leafPos = clampf(s->branchT + (rng_next(&plantRng) - 0.5f) * 0.10f, 0.0f, 1.0f);
        if (leafPos < settingLeafStart) continue;

        Vector3 ad = Vector3RotateByQuaternion((Vector3){0, 1, 0}, s->orientation);
        float adLen = Vector3Length(ad);
        if (adLen < 0.001f) ad = s->direction;
        else ad = Vector3Scale(ad, 1.0f/adLen);

        Vector3 tan, bitan;
        perp_axes(ad, &tan, &bitan);
        float angle = rng_next(&plantRng) * TAU;
        float segLen = fmaxf(0.03f, s->length);
        float rs = (0.025f + rng_next(&plantRng) * 0.11f) * radialMul;
        rs = clampf(rs, 0.004f, 1.80f);
        float alongSpan = segLen * axialMul;
        float along = (rng_next(&plantRng) - 0.5f) * alongSpan;
        Vector3 off = Vector3Add(
            Vector3Add(
                Vector3Scale(tan, cosf(angle) * rs),
                Vector3Scale(bitan, sinf(angle) * rs)
            ),
            Vector3Scale(ad, along)
        );
        float ta = 0.20f + rng_next(&plantRng) * 0.55f;
        Vector3 ld = Vector3Normalize(Vector3Add(
            Vector3Scale(ad, 1.0f - ta),
            Vector3Scale(Vector3Normalize(off), ta)
        ));
        float leafPosJ = (rng_next(&plantRng) - 0.5f) * posJitterRange;
        leafPos = clampf(leafPos + leafPosJ, 0.0f, 1.0f);
        if (leafPos < settingLeafStart) continue;
        float birth = fmaxf(0.0f, growthAge - (0.02f + rng_next(&plantRng) * 0.04f));
        Vector3 worldPos = Vector3Add(s->tipPosition, off);
        if (spawnedNew < newSpawnBudget && leafCount < MAX_LEAVES) {
            spawn_leaf(si, worldPos, ld, s->depth, birth, s->branchIdx, leafPos);
            spawnedNew++;
        } else if (spawnedRecycled < recycleBudget) {
            int recycleIdx = acquire_recyclable_leaf_slot();
            if (recycleIdx < 0) continue;
            recycle_leaf_slot(recycleIdx, si, worldPos, ld, s->depth, birth, s->branchIdx, leafPos);
            spawnedRecycled++;
        } else {
            break;
        }
    }
}

// Distribute the target visible leaf count over active branches.
static void update_cached_density(void) {
    reset_leaf_distribution_cache();
    if (leafCount <= 0 || branchCount <= 0) return;

    float targetBase = clampf(settingLeafDensity, 0.0f, LEAF_TARGET_MAX);
    float targetRamp = leaf_early_count_ramp_multiplier();
    int targetVisible = (int)lroundf(targetBase * targetRamp);
    if (targetVisible <= 0) return;

    refresh_segment_path_metric();
    refresh_global_leaf_height_cutoff();
    int totalEligible = collect_leaf_distribution_stats();
    if (totalEligible < targetVisible) {
        spawn_runtime_leaf_deficit(targetVisible - totalEligible);
        reset_leaf_distribution_cache();
        refresh_segment_path_metric();
        refresh_global_leaf_height_cutoff();
        totalEligible = collect_leaf_distribution_stats();
    }
    if (totalEligible <= 0) return;
    if (targetVisible > totalEligible) targetVisible = totalEligible;
    if (targetVisible <= 0) return;

    int workCount = 0;
    for (int b = 0; b < branchCount; b++) {
        if (!branchActive[b] || cachedBranchEligibleLeaves[b] <= 0) continue;
        cachedBranchWorkList[workCount++] = b;
        cachedBranchLayoutWeightAvg[b] = cachedBranchLayoutWeightSum[b] /
                                         fmaxf(1.0f, (float)cachedBranchEligibleLeaves[b]);
    }
    if (workCount <= 0) return;

    // Allocate by a flattened eligible-weight so sparse branches are not starved.
    float totalShareWeight = 0.0f;
    for (int i = 0; i < workCount; i++) {
        int b = cachedBranchWorkList[i];
        float eligible = (float)cachedBranchEligibleLeaves[b];
        float shareW = powf(fmaxf(1.0f, eligible), LEAF_BRANCH_QUOTA_EXP);
        float dn = clampf((float)branches[b].depth / fmaxf(1.0f, settingMaxDepthF), 0.0f, 1.0f);
        shareW *= lerpf(0.92f, 1.18f, dn);
        cachedBranchShareWeight[b] = shareW;
        totalShareWeight += shareW;
    }
    float invShareWeight = 1.0f / fmaxf(1.0f, totalShareWeight);
    float equalBlend = clampf(LEAF_BRANCH_EQUAL_SHARE_BLEND, 0.0f, 0.95f);
    float equalShare = (float)targetVisible * (equalBlend / fmaxf(1.0f, (float)workCount));
    float weightedScale = (float)targetVisible * (1.0f - equalBlend);

    int assignedTotal = 0;
    float fracCarry = 0.0f;
    int startOffset = 0;
    if (workCount > 0) {
        unsigned int seedMix = (unsigned int)plantSeed * 1103515245u + 12345u;
        startOffset = (int)(seedMix % (unsigned int)workCount);
    }
    for (int k = 0; k < workCount; k++) {
        int i = (startOffset + k) % workCount;
        int b = cachedBranchWorkList[i];
        int eligible = cachedBranchEligibleLeaves[b];
        float weightedNorm = cachedBranchShareWeight[b] * invShareWeight;
        float exactShare = equalShare + weightedScale * weightedNorm;
        int base = (int)floorf(exactShare);
        if (base > eligible) base = eligible;
        cachedBranchAssignedLeaves[b] = base;
        assignedTotal += base;

        float frac = exactShare - (float)base;
        fracCarry += frac;
        if (fracCarry >= 1.0f && cachedBranchAssignedLeaves[b] < eligible) {
            cachedBranchAssignedLeaves[b]++;
            assignedTotal++;
            fracCarry -= 1.0f;
        }
    }

    int remainder = targetVisible - assignedTotal;
    if (remainder > 0) {
        bool progress = true;
        while (remainder > 0 && progress) {
            progress = false;
            for (int k = 0; k < workCount && remainder > 0; k++) {
                int i = (startOffset + k) % workCount;
                int b = cachedBranchWorkList[i];
                if (cachedBranchAssignedLeaves[b] < cachedBranchEligibleLeaves[b]) {
                    cachedBranchAssignedLeaves[b]++;
                    remainder--;
                    progress = true;
                }
            }
        }
    }

    for (int i = 0; i < workCount; i++) {
        int b = cachedBranchWorkList[i];
        int eligible = cachedBranchEligibleLeaves[b];
        cachedBranchLeafQuota[b] = (eligible > 0)
            ? clampf((float)cachedBranchAssignedLeaves[b] / (float)eligible, 0.0f, 1.0f)
            : 0.0f;
    }
}

static bool leaf_visible(const Leaf *lf) {
    if (lf->state == LEAF_FALLING || lf->state == LEAF_GROUNDED) return true;
    if (!leaf_is_distribution_candidate(lf)) return false;
    int b = lf->branchIdx;

    float branchQuota = cachedBranchLeafQuota[b];
    if (branchQuota <= 0.0f) return false;

    float localWeight = leaf_layout_weight(lf->branchPos);
    float avgWeight = fmaxf(0.001f, cachedBranchLayoutWeightAvg[b]);
    float normalizedWeight = localWeight / avgWeight;
    float spanPos = leaf_span_pos(lf->branchPos);
    float coverage = 1.0f - settingLeafStart;
    float spreadFloor = coverage * (0.18f + (1.0f - settingLeafTipBias) * 0.18f);
    float weighted = spreadFloor + (1.0f - spreadFloor) * normalizedWeight;
    float tipPriority = powf(spanPos, lerpf(1.85f, 0.55f, settingLeafTipBias));
    float tipBonus = (0.06f + settingLeafTipBias * 0.32f) * tipPriority * lerpf(0.55f, 1.0f, settingLeafStart);
    float basePenalty = (0.03f + settingLeafTipBias * 0.12f) * (1.0f - tipPriority) * lerpf(0.30f, 1.0f, settingLeafStart);
    float visThreshold = clampf(branchQuota * weighted + tipBonus - basePenalty, 0.0f, 1.0f);
    return lf->densityThreshold < visThreshold;
}

static void update_leaves(float elapsed, float dt) {
    float dragXZ = expf(-3.5f * dt);
    float dragY  = expf(-1.5f * dt);
    float windCullDistSq = (camDist * 1.2f) * (camDist * 1.2f);
    // Every-other-frame update for non-falling leaves: skip odd leaves on even frames
    static int leafFrame = 0;
    leafFrame++;
    int frameParity = leafFrame & 1;
    for (int i = 0; i < leafCount; i++) {
        Leaf *lf = &leaves[i];
        if (!settingLeafFallEnabled && lf->state == LEAF_FALLING) {
            lf->state = LEAF_ATTACHED;
            lf->velocity = (Vector3){0};
            lf->fallTime = 0.0f;
            if (lf->anchorIdx >= 0 && lf->anchorIdx < segmentCount) {
                Segment *seg = &segments[lf->anchorIdx];
                Vector3 local = leaf_runtime_local_offset(lf);
                lf->worldPos = Vector3Add(seg->tipPosition, Vector3RotateByQuaternion(local, seg->orientation));
            }
        }
        if (!leaf_visible(lf) && lf->state != LEAF_FALLING && lf->state != LEAF_GROUNDED) {
            lf->currentScale = 0;
            continue;
        }
        if (lf->state == LEAF_GROWING || lf->state == LEAF_ATTACHED) {
            // Skip every other leaf on alternating frames (halves update cost)
            if ((i & 1) == frameParity && lf->state == LEAF_ATTACHED) continue;
            float ts = smooth01((growthAge - lf->birth)/fmaxf(0.001f, lf->duration));
            lf->currentScale = lerpf(lf->currentScale, lf->finalScale*ts, clampf(dt*6,0,1));
            if (ts >= 0.99f) lf->state = LEAF_ATTACHED;
            if (lf->anchorIdx >= 0 && lf->anchorIdx < segmentCount) {
                Segment *seg = &segments[lf->anchorIdx];
                Vector3 local = leaf_runtime_local_offset(lf);
                lf->worldPos = Vector3Add(seg->tipPosition, Vector3RotateByQuaternion(local, seg->orientation));
            }
            // Wind: skip for tiny leaves, far leaves, and behind-camera leaves
            if (windStrength > 0.001f && lf->currentScale > 0.008f
                && (lf->state == LEAF_ATTACHED || lf->state == LEAF_GROWING)) {
                float ddx = lf->worldPos.x - frustumCamPos.x;
                float ddy = lf->worldPos.y - frustumCamPos.y;
                float ddz = lf->worldPos.z - frustumCamPos.z;
                float distSq2 = ddx*ddx + ddy*ddy + ddz*ddz;
                if (distSq2 < windCullDistSq) {
                    float px = lf->worldPos.x, pz = lf->worldPos.z, py = lf->worldPos.y;
                    float wt = elapsed;
                    float nx, nz;
                    wind_grid_sample(px, pz, &nx, &nz);
                    float heightF = 0.5f + clampf(py*0.12f, 0.0f, 1.5f);
                    int ld = (lf->anchorIdx >= 0 && lf->anchorIdx < segmentCount)
                           ? segments[lf->anchorIdx].depth : 1;
                    float depthF = 0.4f + ld*0.15f;
                    float wm = windStrength * windGustCurrent * heightF * depthF;
                    float phase = lf->swayPhase + wt*(2.2f + depthF*0.6f);
                    lf->worldPos.x += (sinf(phase)*0.08f + nx*0.05f) * wm;
                    lf->worldPos.z += (cosf(phase*0.77f)*0.065f + nz*0.04f) * wm;
                    lf->worldPos.y += sinf(phase*1.4f + nx)*0.02f * wm;
                    lf->windFlutter = sinf(phase*3.5f + nx*2.0f) * 0.35f * clampf(wm, 0, 2.0f);
                }
            }
            lf->age += dt;
            lf->freshness = clampf(1.0f - lf->age/lf->lifespanSec, 0, 1);
            if (settingLeafFallEnabled && lf->age > lf->lifespanSec && lf->state == LEAF_ATTACHED) {
                lf->state = LEAF_FALLING;
                lf->velocity = (Vector3){(rng_next(&plantRng)-0.5f)*0.3f*windStrength, -0.08f,
                                         (rng_next(&plantRng)-0.5f)*0.3f*windStrength};
                lf->fallTime = 0;
            }
        }
        if (lf->state == LEAF_FALLING) {
            lf->fallTime += dt;
            lf->velocity.y -= 0.6f*dt;
            float wp = elapsed*0.43f + lf->swayPhase;
            lf->velocity.x += sinf(wp)*windStrength*0.15f*dt;
            lf->velocity.z += cosf(wp*0.7f)*windStrength*0.1f*dt;
            lf->velocity.x *= dragXZ;
            lf->velocity.z *= dragXZ;
            lf->velocity.y *= dragY;
            lf->velocity.x += sinf(lf->fallTime*4+lf->swayPhase)*0.08f*dt;
            lf->worldPos = Vector3Add(lf->worldPos, Vector3Scale(lf->velocity, dt));
            if (lf->worldPos.y <= 0) { lf->worldPos.y = 0; lf->state = LEAF_GROUNDED; lf->velocity = (Vector3){0}; }
        }
    }
}

static Color leaf_color(float f) {
    // SpeedTree-style: rich green gradient with warm undertones
    // f=1.0 fresh young leaf, f=0.0 old/dying leaf
    if (f > 0.7f) {
        // Young: bright yellow-green → rich green
        float t = (f - 0.7f) / 0.3f;
        return (Color){(unsigned char)lerpf(58, 120, t), (unsigned char)lerpf(142, 180, t),
                       (unsigned char)lerpf(48, 45, t), 255};
    } else if (f > 0.35f) {
        // Mature: rich green → darker green
        float t = (f - 0.35f) / 0.35f;
        return (Color){(unsigned char)lerpf(45, 58, t), (unsigned char)lerpf(105, 142, t),
                       (unsigned char)lerpf(38, 48, t), 255};
    } else {
        // Aging: dark olive → warm brown/orange
        float t = f / 0.35f;
        return (Color){(unsigned char)lerpf(130, 45, t), (unsigned char)lerpf(95, 105, t),
                       (unsigned char)lerpf(20, 38, t), 255};
    }
}

static void draw_sky_gradient(void) {
    // SpeedTree-style sky: gradient from warm horizon to cool zenith
    int sw = GetScreenWidth(), sh = GetScreenHeight();
    Color top    = {135, 170, 220, 255};  // cool blue zenith
    Color mid    = {175, 200, 235, 255};  // light blue
    Color bottom = {220, 215, 195, 255};  // warm atmospheric horizon
    // Draw as 32 horizontal strips (cheap but smooth enough)
    int strips = 32;
    int stripH = (sh + strips - 1) / strips;
    for (int s = 0; s < strips; s++) {
        float t = ((float)s + 0.5f) / (float)strips;
        Color c;
        if (t < 0.5f) {
            float lt = t * 2.0f;
            c = (Color){(unsigned char)lerpf(top.r, mid.r, lt), (unsigned char)lerpf(top.g, mid.g, lt),
                        (unsigned char)lerpf(top.b, mid.b, lt), 255};
        } else {
            float lt = (t - 0.5f) * 2.0f;
            c = (Color){(unsigned char)lerpf(mid.r, bottom.r, lt), (unsigned char)lerpf(mid.g, bottom.g, lt),
                        (unsigned char)lerpf(mid.b, bottom.b, lt), 255};
        }
        DrawRectangle(0, s * stripH, sw, stripH, c);
    }
}

static void draw_ground(void) {
    // Rich ground with subtle color variation
    DrawPlane((Vector3){0,0,0}, (Vector2){100,100}, (Color){82, 98, 62, 255});
    for (float x = -30; x < 30; x += 3)
        for (float z = -30; z < 30; z += 3) {
            float n = sinf(x*1.7f)*cosf(z*2.3f);
            if (n > 0.15f)
                DrawPlane((Vector3){x,0.001f,z}, (Vector2){2.0f,2.0f},
                         (Color){(unsigned char)(72+n*15), (unsigned char)(88+n*12), (unsigned char)(55+n*8), 255});
        }
    // Ground shadow beneath tree (soft dark ellipse)
    for (int r = 0; r < 5; r++) {
        float radius = 12.0f - r * 1.5f;
        float alpha = 0.06f + r * 0.03f;
        Color shadowCol = {0, 0, 0, (unsigned char)(alpha * 255)};
        DrawCylinder((Vector3){0, 0.002f + r*0.001f, 0}, radius, radius, 0.001f, 32, shadowCol);
    }
}

// ─── GPU Leaf Batch ─────────────────────────────────────────────────────────

static Mesh     gpuLeafMesh;
static Material gpuLeafMat;
static bool     gpuLeafReady = false;

static void init_gpu_mesh(Mesh *mesh, Material *mat, bool *ready, int maxVerts, bool withNormals, const char *name) {
    *mesh = (Mesh){0};
    mesh->vertexCount = maxVerts;
    mesh->triangleCount = maxVerts / 3;
    mesh->vertices = (float *)calloc(maxVerts * 3, sizeof(float));
    mesh->colors = (unsigned char *)calloc(maxVerts * 4, sizeof(unsigned char));
    if (withNormals) mesh->normals = (float *)calloc(maxVerts * 3, sizeof(float));
    UploadMesh(mesh, true);
    *mat = LoadMaterialDefault();
    mat->maps[MATERIAL_MAP_DIFFUSE].color = WHITE;
    *ready = true;
    int bytes = maxVerts * (3*(int)sizeof(float)*(withNormals?2:1) + 4);
    printf("GPU %s batch: %d verts (%d KB)\n", name, maxVerts, bytes/1024);
}

static void init_gpu_leaves(void) {
    init_gpu_mesh(&gpuLeafMesh, &gpuLeafMat, &gpuLeafReady, LEAF_BATCH_CAP * LEAF_VERTS_PER, true, "leaf");
}

static void cleanup_gpu_leaves(void) { if (gpuLeafReady) UnloadMesh(gpuLeafMesh); }

static inline void leaf_write_vert(float *v, float *n, unsigned char *c, int idx,
                                   Vector3 p, Vector3 norm, Color cl) {
    int i3 = idx * 3, i4 = idx * 4;
    v[i3] = p.x; v[i3+1] = p.y; v[i3+2] = p.z;
    n[i3] = norm.x; n[i3+1] = norm.y; n[i3+2] = norm.z;
    c[i4] = cl.r; c[i4+1] = cl.g; c[i4+2] = cl.b; c[i4+3] = cl.a;
}

static inline void leaf_write_diamond_front(float *v, float *n, unsigned char *c,
                                            int idx, Vector3 base, Vector3 left, Vector3 tip,
                                            Vector3 right, Vector3 normal, Color cl) {
    leaf_write_vert(v, n, c, idx+0, base,  normal, cl);
    leaf_write_vert(v, n, c, idx+1, left,  normal, cl);
    leaf_write_vert(v, n, c, idx+2, tip,   normal, cl);
    leaf_write_vert(v, n, c, idx+3, base,  normal, cl);
    leaf_write_vert(v, n, c, idx+4, tip,   normal, cl);
    leaf_write_vert(v, n, c, idx+5, right, normal, cl);
}

static inline void leaf_write_diamond_back(float *v, float *n, unsigned char *c,
                                           int idx, Vector3 base, Vector3 left, Vector3 tip,
                                           Vector3 right, Vector3 normal, Color cl) {
    leaf_write_vert(v, n, c, idx+0, base,  normal, cl);
    leaf_write_vert(v, n, c, idx+1, tip,   normal, cl);
    leaf_write_vert(v, n, c, idx+2, left,  normal, cl);
    leaf_write_vert(v, n, c, idx+3, base,  normal, cl);
    leaf_write_vert(v, n, c, idx+4, right, normal, cl);
    leaf_write_vert(v, n, c, idx+5, tip,   normal, cl);
}

static void build_and_draw_leaf_batch(void) {
    if (!gpuLeafReady) return;
    float *verts = gpuLeafMesh.vertices;
    float *norms = gpuLeafMesh.normals;
    unsigned char *cols = gpuLeafMesh.colors;
    int vi = 0;
    int maxVi = LEAF_BATCH_CAP * LEAF_VERTS_PER;

    Vector3 camPos = frustumCamPos;
    float lodNearSq = (camDist * 0.25f) * (camDist * 0.25f);
    float lodMidSq  = (camDist * 0.5f)  * (camDist * 0.5f);
    float lodFarSq  = (camDist * 1.0f)  * (camDist * 1.0f);
    float lodCullSq = (camDist * 1.8f)  * (camDist * 1.8f);

    for (int i = 0; i < leafCount && vi + LEAF_VERTS_PER <= maxVi; i++) {
        const Leaf *lf = &leaves[i];
        if (!leaf_visible(lf)) continue;
        if (lf->currentScale < 0.001f) continue;
        if (!frustum_visible(lf->worldPos, -3.0f)) continue;

        float dx = lf->worldPos.x - camPos.x;
        float dy = lf->worldPos.y - camPos.y;
        float dz = lf->worldPos.z - camPos.z;
        float distSq = dx*dx + dy*dy + dz*dz;
        if (distSq > lodCullSq) continue;

        float sc = lf->currentScale;
        Color col = leaf_color(lf->freshness);
        Vector3 pos = lf->worldPos, dir = lf->direction;

        if (distSq > lodFarSq) {
            // LOD far: single triangle (3 verts)
            Vector3 right = Vector3Normalize(Vector3CrossProduct(dir, perp_helper(dir)));
            Vector3 faceN = Vector3Normalize(Vector3CrossProduct(right, dir));
            float hw = sc * settingLeafWidth * 0.85f;
            float hl = sc * 0.6f;
            Vector3 tip = Vector3Add(pos, Vector3Scale(dir, hl));
            Vector3 bl  = Vector3Add(pos, Vector3Scale(right, -hw));
            Vector3 br  = Vector3Add(pos, Vector3Scale(right, hw));
            leaf_write_vert(verts, norms, cols, vi+0, bl,  faceN, col);
            leaf_write_vert(verts, norms, cols, vi+1, br,  faceN, col);
            leaf_write_vert(verts, norms, cols, vi+2, tip, faceN, col);
            vi += 3;
            continue;
        }

        // Apply wind flutter
        if (lf->windFlutter != 0.0f) {
            Vector3 fa = Vector3CrossProduct(dir, (Vector3){0,1,0});
            float fl = Vector3Length(fa);
            if (fl > 0.001f) dir = vec3_rotate_axis(dir, Vector3Scale(fa, 1.0f/fl), lf->windFlutter);
        }

        Vector3 right = Vector3Normalize(Vector3CrossProduct(dir, perp_helper(dir)));
        Vector3 faceN = Vector3Normalize(Vector3CrossProduct(right, dir));
        float hw = sc * settingLeafWidth;
        float hl = sc * 0.8f;

        if (distSq > lodMidSq) {
            // LOD mid: 2-triangle diamond (6 verts)
            Vector3 tip  = Vector3Add(pos, Vector3Scale(dir, hl));
            Vector3 base = Vector3Add(pos, Vector3Scale(dir, -hl * 0.15f));
            Vector3 left = Vector3Add(pos, Vector3Scale(right, -hw));
            Vector3 rght = Vector3Add(pos, Vector3Scale(right, hw));
            leaf_write_diamond_front(verts, norms, cols, vi, base, left, tip, rght, faceN, col);
            vi += 6;
        } else if (distSq > lodNearSq) {
            // LOD near-mid: diamond with curl (6 verts)
            float curl = sinf(lf->swayPhase + lf->age * 0.3f) * 0.03f * sc;
            Vector3 tip  = Vector3Add(pos, Vector3Scale(dir, hl));
            Vector3 base = Vector3Add(pos, Vector3Scale(dir, -hl * 0.15f));
            Vector3 left = Vector3Add(Vector3Add(pos, Vector3Scale(dir, hl*0.35f)),
                              Vector3Add(Vector3Scale(right, -hw), (Vector3){0, curl, 0}));
            Vector3 rght = Vector3Add(Vector3Add(pos, Vector3Scale(dir, hl*0.35f)),
                              Vector3Add(Vector3Scale(right, hw), (Vector3){0, -curl, 0}));
            leaf_write_diamond_front(verts, norms, cols, vi, base, left, tip, rght, faceN, col);
            vi += 6;
        } else {
            // LOD closest: 4-triangle leaf with curl + back faces
            float curl = sinf(lf->swayPhase + lf->age * 0.3f) * 0.03f * sc;
            Vector3 tip, base, left, rght;
            if (lf->state == LEAF_GROUNDED) {
                tip  = Vector3Add(pos, Vector3Scale(right, hl));
                base = Vector3Add(pos, Vector3Scale(right, -hl));
                left = Vector3Add(pos, (Vector3){0, 0.002f, -hw});
                rght = Vector3Add(pos, (Vector3){0, 0.002f, hw});
                faceN = (Vector3){0, 1, 0};  // grounded leaves face up
            } else {
                tip  = Vector3Add(pos, Vector3Scale(dir, hl));
                base = Vector3Add(pos, Vector3Scale(dir, -hl * 0.15f));
                left = Vector3Add(Vector3Add(pos, Vector3Scale(dir, hl * 0.35f)),
                                  Vector3Add(Vector3Scale(right, -hw), (Vector3){0, curl, 0}));
                rght = Vector3Add(Vector3Add(pos, Vector3Scale(dir, hl * 0.35f)),
                                  Vector3Add(Vector3Scale(right, hw), (Vector3){0, -curl, 0}));
            }
            Vector3 backN = Vector3Scale(faceN, -1.0f);
            // Front face
            leaf_write_diamond_front(verts, norms, cols, vi, base, left, tip, rght, faceN, col);
            // Back face (flipped normal for two-sided shading)
            leaf_write_diamond_back(verts, norms, cols, vi+6, base, left, tip, rght, backN, col);
            vi += LEAF_VERTS_PER;
        }
    }

    if (vi > 0) {
        gpuLeafMesh.vertexCount   = vi;
        gpuLeafMesh.triangleCount = vi / 3;
        UpdateMeshBuffer(gpuLeafMesh, 0, verts, vi * 3 * sizeof(float), 0);
        UpdateMeshBuffer(gpuLeafMesh, 2, norms, vi * 3 * sizeof(float), 0);
        UpdateMeshBuffer(gpuLeafMesh, 3, cols,  vi * 4 * sizeof(unsigned char), 0);
        DrawMesh(gpuLeafMesh, gpuLeafMat, MatrixIdentity());
    }
    perf.lastBatchedLeaves = vi / LEAF_VERTS_PER;
    perf.lastBatchedVerts  = vi;
}

// ─── GPU Segment Batch ──────────────────────────────────────────────────────

static Mesh     gpuSegMesh;
static Material gpuSegMat;
static bool     gpuSegReady = false;

// Precomputed sin/cos table for cylinder ring
static float segCosTable[SEG_SLICES];
static float segSinTable[SEG_SLICES];

static void init_gpu_segments(void) {
    for (int i = 0; i < SEG_SLICES; i++) {
        float a = (float)i / SEG_SLICES * TAU;
        segCosTable[i] = cosf(a);
        segSinTable[i] = sinf(a);
    }
    init_gpu_mesh(&gpuSegMesh, &gpuSegMat, &gpuSegReady, SEG_BATCH_CAP * SEG_VERTS_PER, true, "seg");
}

static void cleanup_gpu_segments(void) { if (gpuSegReady) UnloadMesh(gpuSegMesh); }


static inline void seg_write_vert(float *v, float *n, unsigned char *c,
                                  int *vi, Vector3 pos, Vector3 norm, Color col) {
    int i3 = (*vi)*3, i4 = (*vi)*4;
    v[i3]=pos.x; v[i3+1]=pos.y; v[i3+2]=pos.z;
    n[i3]=norm.x; n[i3+1]=norm.y; n[i3+2]=norm.z;
    c[i4]=col.r; c[i4+1]=col.g; c[i4+2]=col.b; c[i4+3]=255;
    (*vi)++;
}

static void build_and_draw_segment_batch(void) {
    if (!gpuSegReady) return;
    float realism = realism_norm();
    float *verts  = gpuSegMesh.vertices;
    float *norms  = gpuSegMesh.normals;
    unsigned char *cols = gpuSegMesh.colors;
    int vi = 0;
    int maxVi = SEG_BATCH_CAP * SEG_VERTS_PER;

    for (int si = 0; si < segmentCount && vi + SEG_VERTS_PER <= maxVi; si++) {
        const Segment *s = &segments[si];
        cachedSegRenderBaseRadius[si] = 0.0f;
        cachedSegRenderTipRadius[si] = 0.0f;
        if (!branchActive[s->branchIdx]) continue;
        if (s->currentGrowth < 0.001f) continue;
        float renderSegRadius = segment_effective_radius(s);

        float trunkLenScale = trunk_length_scale_live();
        float branchLenScale = branch_length_scale_live();
        float lenScale = (s->depth == 0) ? trunkLenScale : branchLenScale;
        float gl = fmaxf(0.001f, s->length * s->currentGrowth * lenScale);
        float rg = 0.06f + s->currentGrowth * 0.94f;
        float thicknessScale = powf(branch_thickness_slider_scale(), 1.05f);
        thicknessScale = clampf(thicknessScale, 0.08f, 8.00f);
        float trunkRadiusScale = clampf(settingTrunkRadius / 0.55f, 0.15f, 3.00f);
        float trunkInfluence = expf(-0.60f * s->depth);
        float radiusScale = lerpf(thicknessScale, trunkRadiusScale, trunkInfluence);
        float baseR = renderSegRadius * 0.43f * rg * radiusScale;
        float taperDepthGain = lerpf(0.010f, 0.004f, realism);
        float taperTip = fminf(settingTaper + s->depth * taperDepthGain, 0.99f);
        float tbSeg = segment_taper_blend(s);
        float tbStrong = (s->depth == 0)
            ? powf(tbSeg, lerpf(0.72f, 0.95f, realism))
            : powf(tbSeg, lerpf(0.52f, 0.75f, realism));
        float tipExp = (s->depth == 0)
            ? lerpf(lerpf(0.96f, 1.12f, tbStrong), lerpf(0.92f, 1.00f, tbStrong), realism)
            : lerpf(lerpf(0.78f, 1.40f, tbStrong), lerpf(0.72f, 1.15f, tbStrong), realism);
        float taperTipAgg = powf(clampf(taperTip, 0.02f, 0.999f), tipExp);
        float tipFactor = lerpf(1.0f, taperTipAgg, tbStrong);
        if (s->depth == 0) {
            // Prevent continuity clamp from over-thinning trunk compared to the base taper.
            float trunkFloor = lerpf(fmaxf(0.68f, taperTip), fmaxf(0.86f, taperTip), realism);
            float trunkMinTip = lerpf(1.0f, trunkFloor, tbSeg * lerpf(0.90f, 0.65f, realism));
            if (tipFactor < trunkMinTip) tipFactor = trunkMinTip;
        }
        float tipR  = baseR * tipFactor;
        if (segment_is_break_boundary(s)) {
            // Broken branch/trunk ends should look chopped, not smoothly tapered.
            float jag = 0.82f + 0.16f * s->breakNoise;
            tipR = baseR * clampf(jag, 0.72f, 1.00f);
        }

        // Continuity clamp:
        // - branches: cap by parent tip radius
        // - trunk chain: cap by parent base radius to avoid over-thinning collapse
        if (s->parentIdx >= 0 && s->parentIdx < segmentCount) {
            int parentIdx = s->parentIdx;
            float parentCapR = cachedSegRenderTipRadius[parentIdx];
            if (s->depth == 0 && segments[parentIdx].depth == 0) {
                float parentBaseR = cachedSegRenderBaseRadius[parentIdx];
                if (parentBaseR > 0.00001f) parentCapR = parentBaseR;
            }
            if (parentCapR > 0.00001f) {
                if (baseR > parentCapR) baseR = parentCapR;
                if (tipR > parentCapR) tipR = parentCapR;
            }
        }
        if (tipR > baseR) tipR = baseR;
        baseR = fmaxf(baseR, 0.00005f);
        tipR = fmaxf(tipR, 0.00002f);
        cachedSegRenderBaseRadius[si] = baseR;
        cachedSegRenderTipRadius[si] = tipR;

        // Frustum cull segments behind camera
        if (!frustum_visible(s->start, -5.0f)) continue;
        // Skip rendering tiny deep twigs (invisible at distance)
        if (s->depth >= 4 && baseR < 0.015f) continue;

        // Segment axis in world space
        Vector3 basePos = s->start;
        Vector3 localUp = Vector3RotateByQuaternion((Vector3){0, gl, 0}, s->orientation);
        Vector3 tipPos  = Vector3Add(basePos, localUp);

        // Two perpendicular axes for the cylinder ring
        Vector3 axDir = Vector3Normalize(localUp);
        Vector3 perp1, perp2;
        perp_axes(axDir, &perp1, &perp2);

        Color c = s->color;
        // Slightly darker color for shading variation
        Color cDark = (Color){
            (unsigned char)(c.r > 20 ? c.r - 20 : 0),
            (unsigned char)(c.g > 12 ? c.g - 12 : 0),
            c.b, 255
        };

        for (int i = 0; i < SEG_SLICES; i++) {
            int j = (i + 1) % SEG_SLICES;
            float ci = segCosTable[i], si2 = segSinTable[i];
            float cj = segCosTable[j], sj  = segSinTable[j];

            // Base ring vertices
            Vector3 bI = Vector3Add(basePos, Vector3Add(
                Vector3Scale(perp1, ci * baseR), Vector3Scale(perp2, si2 * baseR)));
            Vector3 bJ = Vector3Add(basePos, Vector3Add(
                Vector3Scale(perp1, cj * baseR), Vector3Scale(perp2, sj * baseR)));
            // Tip ring vertices
            Vector3 tI = Vector3Add(tipPos, Vector3Add(
                Vector3Scale(perp1, ci * tipR), Vector3Scale(perp2, si2 * tipR)));
            Vector3 tJ = Vector3Add(tipPos, Vector3Add(
                Vector3Scale(perp1, cj * tipR), Vector3Scale(perp2, sj * tipR)));

            // Normal (outward from cylinder axis, approximate)
            Vector3 nI = Vector3Normalize(Vector3Add(Vector3Scale(perp1, ci), Vector3Scale(perp2, si2)));
            Vector3 nJ = Vector3Normalize(Vector3Add(Vector3Scale(perp1, cj), Vector3Scale(perp2, sj)));

            // Alternating face colors for subtle shading
            Color fc = (i & 1) ? c : cDark;

            // Tri 1: bI, tI, bJ  |  Tri 2: bJ, tI, tJ
            seg_write_vert(verts, norms, cols, &vi, bI, nI, fc);
            seg_write_vert(verts, norms, cols, &vi, tI, nI, fc);
            seg_write_vert(verts, norms, cols, &vi, bJ, nJ, fc);
            seg_write_vert(verts, norms, cols, &vi, bJ, nJ, fc);
            seg_write_vert(verts, norms, cols, &vi, tI, nI, fc);
            seg_write_vert(verts, norms, cols, &vi, tJ, nJ, fc);
        }
    }

    if (vi > 0) {
        gpuSegMesh.vertexCount   = vi;
        gpuSegMesh.triangleCount = vi / 3;
        UpdateMeshBuffer(gpuSegMesh, 0, verts, vi * 3 * sizeof(float), 0);
        UpdateMeshBuffer(gpuSegMesh, 1, norms, vi * 3 * sizeof(float), 0);
        UpdateMeshBuffer(gpuSegMesh, 3, cols,  vi * 4 * sizeof(unsigned char), 0);
        DrawMesh(gpuSegMesh, gpuSegMat, MatrixIdentity());
    }
    perf.lastBatchedSegs     = vi / SEG_VERTS_PER;
    perf.lastBatchedSegVerts = vi;
}

static void init_shaders(void) {
    branchShader = LoadShaderFromMemory(branchVS, branchFS);
    branchSunDirLoc  = GetShaderLocation(branchShader, "sunDir");
    branchViewPosLoc = GetShaderLocation(branchShader, "viewPos");
    branchAmbientLoc = GetShaderLocation(branchShader, "ambientStrength");

    leafShader = LoadShaderFromMemory(leafVS, leafFS);
    leafSunDirLoc  = GetShaderLocation(leafShader, "sunDir");
    leafViewPosLoc = GetShaderLocation(leafShader, "viewPos");
    leafAmbientLoc = GetShaderLocation(leafShader, "ambientStrength");

    // Set default ambient
    float amb = 0.32f;
    SetShaderValue(branchShader, branchAmbientLoc, &amb, SHADER_UNIFORM_FLOAT);
    SetShaderValue(leafShader,   leafAmbientLoc,   &amb, SHADER_UNIFORM_FLOAT);

    printf("Shaders loaded: branch(%d) leaf(%d)\n", branchShader.id, leafShader.id);
}

static inline void set_shared_shader_vec3(int branchLoc, int leafLoc, const float value[3]) {
    SetShaderValue(branchShader, branchLoc, value, SHADER_UNIFORM_VEC3);
    SetShaderValue(leafShader,   leafLoc,   value, SHADER_UNIFORM_VEC3);
}

static void update_shader_uniforms(float elapsed) {
    // Slowly rotating sun for dynamic lighting (SpeedTree-style)
    sunAngle = elapsed * 0.05f;  // very slow rotation
    float sunElev = 0.85f;  // sun elevation (rad)
    float sunDir[3] = {
        cosf(sunAngle) * cosf(sunElev),
        sinf(sunElev),
        sinf(sunAngle) * cosf(sunElev)
    };
    // Normalize
    float sl = sqrtf(sunDir[0]*sunDir[0] + sunDir[1]*sunDir[1] + sunDir[2]*sunDir[2]);
    sunDir[0] /= sl; sunDir[1] /= sl; sunDir[2] /= sl;

    set_shared_shader_vec3(branchSunDirLoc, leafSunDirLoc, sunDir);

    float vp[3] = { frustumCamPos.x, frustumCamPos.y, frustumCamPos.z };
    set_shared_shader_vec3(branchViewPosLoc, leafViewPosLoc, vp);
}

static void cleanup_shaders(void) {
    UnloadShader(branchShader);
    UnloadShader(leafShader);
}


// ─── Plant Presets ──────────────────────────────────────────────────────────

typedef struct {
    const char *name;
    float curvature, leafDensity, leafSize, leafWidth;
    float trunkCurve, trunkTwist, trunkUpright, branchCurl, branchTwist;
    float branching, photoTropism;
    float leafCluster, leafSpread, leafGrouping, leafEarly, leafStart, leafTipBias;
    float branchSag, gravity, randomness, wind, growSpeed, realism;
    float trunkTaperBlend, branchTaperBlend;
    float trunkHeight, trunkRadius, branchStart, spread;
    float branchLen, thickness, crownShape, maxDepth, taper;
    float leafGlobalStart;
    float trunkBreakage, branchBreakage;
    bool  leafFallEnabled, leafEarlyRampEnabled;
} PlantPreset;

static const PlantPreset presets[] = {
    // 1: User Snapshot (2026-02-10 16:53:43)
    { "User Snapshot",
      1.50f, 1.50f, 2.80f, 0.443f,
      0.20f, 0.10f, 0.88f, 5.00f, 5.00f,
      1.461f, 0.405f,
      1.00f, 0.05f, 1.295f, 0.063f, 0.00f, 0.60f,
      1.50f, 0.55f, 0.75f, 0.00f, 0.16f,
      0.90f, 0.55f, 0.747f,
      14.0f, 0.55f, 0.00f, 0.453f,
      0.841f, 2.006f, 0.642f, 14.0f, 0.84f,
      0.00f, 0.00f, 0.00f, false, true },
    // 2: Pine — tall columnar conifer
    { "Pine",
      0.12f, 0.88f, 0.45f, 0.14f,
      0.05f, 0.03f, 0.98f, 0.30f, 0.12f,
      1.00f, 0.28f,
      0.70f, 0.44f, 0.70f, 0.52f, 0.30f, 0.92f,
      0.10f, 0.45f, 0.30f, 0.18f, 0.20f,
      0.95f, 0.62f, 0.82f,
      23.0f, 0.50f, 0.08f, 0.22f,
      0.42f, 0.42f, 0.10f, 13.0f, 0.88f,
      0.00f, 0.00f, 0.00f, false, true },
    // 3: Willow — weeping droopy tree
    { "Willow",
      0.72f, 0.92f, 1.12f, 0.30f,
      0.40f, 0.25f, 0.65f, 0.95f, 0.55f,
      1.00f, 0.08f,
      1.30f, 1.20f, 0.48f, 0.80f, 0.08f, 0.48f,
      1.15f, 1.45f, 0.85f, 0.45f, 0.18f,
      0.88f, 0.54f, 0.78f,
      15.0f, 0.58f, 0.14f, 0.60f,
      0.84f, 0.54f, 0.86f, 12.0f, 0.82f,
      0.00f, 0.00f, 0.00f, false, true },
    // 4: Bush — short wide shrub
    { "Bush",
      0.35f, 1.20f, 0.72f, 0.42f,
      0.70f, 0.45f, 0.45f, 0.85f, 0.65f,
      1.28f, 0.08f,
      1.45f, 1.42f, 0.74f, 0.88f, 0.04f, 0.34f,
      0.16f, 0.25f, 1.00f, 0.16f, 0.30f,
      0.84f, 0.36f, 0.64f,
      3.8f,  0.38f, 0.0f,  0.82f,
      0.78f, 0.72f, 0.90f, 8.0f,  0.78f,
      0.00f, 0.00f, 0.00f, false, true },
    // 5: Grass/Fern — tiny ground cover
    { "Grass",
      0.85f, 0.75f, 1.80f, 0.16f,
      0.10f, 0.16f, 0.74f, 0.95f, 0.75f,
      0.85f, 0.35f,
      1.20f, 0.92f, 0.82f, 0.88f, 0.20f, 0.70f,
      0.08f, 0.16f, 1.10f, 0.80f, 0.55f,
      0.80f, 0.15f, 0.48f,
      2.0f,  0.03f, 0.0f,  0.24f,
      0.64f, 0.24f, 0.20f, 6.0f,  0.74f,
      0.00f, 0.00f, 0.00f, false, true },
};
static const int presetCount = sizeof(presets)/sizeof(presets[0]);

static float legacy_leaf_density_to_target(float legacyDensity) {
    float n = clampf(legacyDensity / 1.5f, 0.0f, 1.0f);
    return lerpf(0.0f, LEAF_TARGET_MAX, powf(n, 0.92f));
}

static void apply_preset(int idx) {
    if (idx < 0 || idx >= presetCount) return;
    const PlantPreset *p = &presets[idx];
    settingCurvature     = p->curvature;
    settingLeafDensity   = legacy_leaf_density_to_target(p->leafDensity);
    settingLeafSize      = p->leafSize;
    settingLeafWidth     = p->leafWidth;
    settingLeafGrouping  = p->leafGrouping;
    settingLeafEarly     = p->leafEarly;
    settingTrunkCurve    = p->trunkCurve;
    settingTrunkTwist    = p->trunkTwist;
    settingTrunkUpright  = p->trunkUpright;
    settingBranchCurl    = p->branchCurl;
    settingBranchTwist   = p->branchTwist;
    settingBranching     = p->branching;
    settingPhotoTropism  = p->photoTropism;
    settingLeafCluster   = p->leafCluster;
    settingLeafSpread    = p->leafSpread;
    settingLeafStart     = p->leafStart;
    settingLeafGlobalStart = p->leafGlobalStart;
    settingLeafTipBias   = p->leafTipBias;
    settingBranchSag     = p->branchSag;
    settingGravity       = p->gravity;
    settingRandomness    = p->randomness;
    windStrength         = p->wind;
    growthSpeed          = p->growSpeed;
    settingRealism       = p->realism;
    settingTrunkHeight   = p->trunkHeight;
    settingTrunkRadius   = p->trunkRadius;
    settingBranchStart   = p->branchStart;
    settingBranchSpread  = p->spread;
    settingBranchLenRatio= p->branchLen;
    settingBranchRadRatio= p->thickness;
    settingCrownShape    = p->crownShape;
    settingMaxDepthF     = p->maxDepth;
    settingTaper         = p->taper;
    settingTrunkTaperBlend  = p->trunkTaperBlend;
    settingBranchTaperBlend = p->branchTaperBlend;
    settingTrunkBreakage = p->trunkBreakage;
    settingBranchBreakage = p->branchBreakage;
    settingLeafFallEnabled = p->leafFallEnabled;
    settingLeafEarlyCountRamp = p->leafEarlyRampEnabled;
    printf("Preset: %s\n", p->name);
}

// ─── Slider panel helpers ───────────────────────────────────────────────────

static const char *slider_section_name(SliderSection sec) {
    switch (sec) {
        case SLIDER_SEC_TRUNK:    return "Trunk";
        case SLIDER_SEC_BRANCHES: return "Branches";
        case SLIDER_SEC_LEAVES:   return "Leaves";
        case SLIDER_SEC_SIM:      return "Environment";
        default:                  return "Controls";
    }
}

static Color slider_section_color(SliderSection sec) {
    switch (sec) {
        case SLIDER_SEC_TRUNK:    return (Color){220, 190, 130, 220};
        case SLIDER_SEC_BRANCHES: return (Color){200, 220, 160, 220};
        case SLIDER_SEC_LEAVES:   return (Color){170, 225, 170, 220};
        case SLIDER_SEC_SIM:      return (Color){160, 200, 235, 220};
        default:                  return (Color){190, 210, 225, 220};
    }
}

static float slider_content_height(void) {
    float y = 0.0f;
    SliderSection prev = SLIDER_SEC_COUNT;
    for (int i = 0; i < sliderCount; i++) {
        SliderSection sec = sliders[i].section;
        if (i == 0 || sec != prev) {
            y += SECTION_TOP_GAP + SECTION_HEADER_H + SECTION_BOTTOM_GAP;
            prev = sec;
        }
        y += SLIDER_ROW_H;
    }
    return y + 6.0f;
}

static Rectangle slider_panel_rect(void) {
    int sw = GetScreenWidth();
    int sh = GetScreenHeight();
    float desiredH = PANEL_HEADER_H + slider_content_height() + PANEL_FOOTER_H;
    float maxH = (float)sh - 20.0f;
    if (maxH < PANEL_MIN_H) maxH = fmaxf(140.0f, (float)sh - 8.0f);
    float panelH = fminf(desiredH, maxH);
    return (Rectangle){ sw - PANEL_W - 10, 10, PANEL_W, panelH };
}

static Rectangle slider_content_view_rect(void) {
    Rectangle pr = slider_panel_rect();
    float h = pr.height - PANEL_HEADER_H - PANEL_FOOTER_H;
    if (h < 48.0f) h = 48.0f;
    float w = pr.width - PANEL_PAD*2 - SCROLLBAR_W - 10.0f;
    if (w < 120.0f) w = 120.0f;
    return (Rectangle){ pr.x + PANEL_PAD, pr.y + PANEL_HEADER_H, w, h };
}

static float slider_max_scroll(void) {
    Rectangle view = slider_content_view_rect();
    float overflow = slider_content_height() - view.height;
    return (overflow > 0.0f) ? overflow : 0.0f;
}

static float slider_content_track_y(int idx) {
    float y = 0.0f;
    SliderSection prev = SLIDER_SEC_COUNT;
    for (int i = 0; i <= idx && i < sliderCount; i++) {
        SliderSection sec = sliders[i].section;
        if (i == 0 || sec != prev) {
            y += SECTION_TOP_GAP + SECTION_HEADER_H + SECTION_BOTTOM_GAP;
            prev = sec;
        }
        if (i == idx) return y;
        y += SLIDER_ROW_H;
    }
    return y;
}

static Rectangle slider_track_rect(int idx) {
    Rectangle view = slider_content_view_rect();
    float localY = slider_content_track_y(idx) - sliderScrollY;
    float trackW = fminf((float)SLIDER_W, view.width);
    return (Rectangle){ view.x, view.y + localY, trackW, SLIDER_H };
}

static Rectangle slider_hit_rect(int idx) {
    Rectangle tr = slider_track_rect(idx);
    return (Rectangle){ tr.x - 6, tr.y - 8, tr.width + 12, tr.height + 16 };
}

static Rectangle slider_scrollbar_rect(void) {
    Rectangle pr = slider_panel_rect();
    Rectangle view = slider_content_view_rect();
    return (Rectangle){ pr.x + pr.width - PANEL_PAD - SCROLLBAR_W, view.y, SCROLLBAR_W, view.height };
}

static Rectangle leaf_fall_checkbox_rect(void) {
    Rectangle pr = slider_panel_rect();
    return (Rectangle){ pr.x + PANEL_PAD, pr.y + pr.height - 76.0f, 14.0f, 14.0f };
}

static Rectangle leaf_early_ramp_checkbox_rect(void) {
    Rectangle pr = slider_panel_rect();
    return (Rectangle){ pr.x + PANEL_PAD, pr.y + pr.height - 56.0f, 14.0f, 14.0f };
}

static void update_sliders(void) {
    Vector2 mouse = GetMousePosition();
    Rectangle panel = slider_panel_rect();
    sliderHovered = CheckCollisionPointRec(mouse, panel);
    float maxScroll = slider_max_scroll();
    sliderScrollY = clampf(sliderScrollY, 0.0f, maxScroll);

    if (sliderHovered && maxScroll > 0.0f) {
        float wheel = GetMouseWheelMove();
        if (wheel != 0.0f) {
            sliderScrollY = clampf(sliderScrollY - wheel * (SLIDER_ROW_H * 1.35f), 0.0f, maxScroll);
        }
    }

    if (IsMouseButtonReleased(MOUSE_BUTTON_LEFT)) activeSlider = -1;

    if (IsMouseButtonPressed(MOUSE_BUTTON_LEFT) && activeSlider < 0) {
        Rectangle cbFall = leaf_fall_checkbox_rect();
        if (CheckCollisionPointRec(mouse, cbFall)) {
            settingLeafFallEnabled = !settingLeafFallEnabled;
            return;
        }
        Rectangle cbEarly = leaf_early_ramp_checkbox_rect();
        if (CheckCollisionPointRec(mouse, cbEarly)) {
            settingLeafEarlyCountRamp = !settingLeafEarlyCountRamp;
            return;
        }
        for (int i = 0; i < sliderCount; i++) {
            if (CheckCollisionPointRec(mouse, slider_hit_rect(i))) {
                activeSlider = i;
                break;
            }
        }
    }

    if (activeSlider >= 0 && IsMouseButtonDown(MOUSE_BUTTON_LEFT)) {
        SliderDef *sd = &sliders[activeSlider];
        Rectangle tr = slider_track_rect(activeSlider);
        float t = clampf((mouse.x - tr.x) / tr.width, 0, 1);
        float newVal = lerpf(sd->minVal, sd->maxVal, t);
        if (fabsf(newVal - *sd->value) > 0.001f) {
            *sd->value = newVal;
            update_branch_visibility();
        }
    }
}

static void draw_slider_panel(void) {
    Rectangle pr = slider_panel_rect();
    Rectangle view = slider_content_view_rect();
    float maxScroll = slider_max_scroll();
    sliderScrollY = clampf(sliderScrollY, 0.0f, maxScroll);
    // Panel background
    DrawRectangleRounded(pr, 0.06f, 8, (Color){15, 18, 25, 200});
    DrawRectangleRoundedLinesEx(pr, 0.06f, 8, 1.0f, (Color){80, 100, 120, 180});

    // Title
    DrawText("Tree Controls", (int)pr.x + PANEL_PAD, (int)pr.y + 10, 18, (Color){200,220,240,255});

    Vector2 mouse = GetMousePosition();

    BeginScissorMode((int)view.x, (int)view.y, (int)view.width, (int)view.height);
    float yCursor = view.y - sliderScrollY;
    SliderSection prevSec = SLIDER_SEC_COUNT;
    for (int i = 0; i < sliderCount; i++) {
        SliderDef *sd = &sliders[i];
        if (i == 0 || sd->section != prevSec) {
            yCursor += SECTION_TOP_GAP;
            Color secCol = slider_section_color(sd->section);
            int sy = (int)yCursor;
            DrawLine((int)view.x, sy + 10, (int)(view.x + view.width - 4), sy + 10, (Color){secCol.r, secCol.g, secCol.b, 130});
            DrawText(slider_section_name(sd->section), (int)view.x, sy, 11, secCol);
            yCursor += SECTION_HEADER_H + SECTION_BOTTOM_GAP;
            prevSec = sd->section;
        }

        Rectangle tr = { view.x, yCursor, fminf((float)SLIDER_W, view.width), SLIDER_H };
        float t = clampf((*sd->value - sd->minVal) / (sd->maxVal - sd->minVal), 0, 1);

        // Label
        int ly = (int)tr.y - 13;
        Color labelCol = sd->needsRegen ? (Color){220,190,130,230} : (Color){180,230,180,230};
        DrawText(sd->label, (int)tr.x, ly, 12, labelCol);
        // Value text
        const char *valTxt = (sd->value == &settingLeafDensity)
            ? TextFormat("%.0f", *sd->value)
            : TextFormat("%.2f", *sd->value);
        int vw = MeasureText(valTxt, 12);
        DrawText(valTxt, (int)(tr.x + tr.width - vw), ly, 12, WHITE);

        // Track background
        DrawRectangleRounded(tr, 0.5f, 4, (Color){40, 48, 60, 220});

        // Filled portion
        Rectangle filled = { tr.x, tr.y, tr.width * t, tr.height };
        Color barCol = sd->needsRegen ? (Color){200, 160, 80, 220} : (Color){80, 180, 100, 220};
        if (activeSlider == i) {
            barCol.r = (unsigned char)fminf(barCol.r + 40, 255);
            barCol.g = (unsigned char)fminf(barCol.g + 40, 255);
        }
        DrawRectangleRounded(filled, 0.5f, 4, barCol);

        // Handle knob
        float hx = tr.x + tr.width * t;
        float hy = tr.y + tr.height * 0.5f;
        float hr = 6.0f;
        bool hov = CheckCollisionPointRec(mouse, slider_hit_rect(i));
        Color knobCol = (activeSlider == i) ? (Color){255,255,255,255}
                      : hov ? (Color){220,235,255,255}
                      : (Color){190,200,215,240};
        DrawCircle((int)hx, (int)hy, hr, knobCol);
        DrawCircleLines((int)hx, (int)hy, hr, (Color){60,70,80,200});
        yCursor += SLIDER_ROW_H;
    }
    EndScissorMode();

    if (maxScroll > 0.0f) {
        Rectangle sb = slider_scrollbar_rect();
        DrawRectangleRounded(sb, 0.7f, 3, (Color){30, 36, 48, 220});
        float thumbH = fmaxf(24.0f, sb.height * (view.height / fmaxf(1.0f, slider_content_height())));
        float t = sliderScrollY / fmaxf(0.001f, maxScroll);
        Rectangle thumb = { sb.x, sb.y + t * (sb.height - thumbH), sb.width, thumbH };
        DrawRectangleRounded(thumb, 0.7f, 3, (Color){95, 130, 165, 230});
    }

    // Legend
    Rectangle cbFall = leaf_fall_checkbox_rect();
    bool cbFallHover = CheckCollisionPointRec(mouse, (Rectangle){ cbFall.x - 4, cbFall.y - 4, cbFall.width + 8, cbFall.height + 8 });
    DrawRectangleRounded(cbFall, 0.22f, 3, (Color){35, 42, 54, 240});
    DrawRectangleRoundedLinesEx(cbFall, 0.22f, 3, 1.0f, cbFallHover ? (Color){180,220,250,220} : (Color){110,140,170,190});
    if (settingLeafFallEnabled) {
        DrawLineEx((Vector2){cbFall.x + 3, cbFall.y + 8}, (Vector2){cbFall.x + 6, cbFall.y + 11}, 2.0f, (Color){160,255,180,255});
        DrawLineEx((Vector2){cbFall.x + 6, cbFall.y + 11}, (Vector2){cbFall.x + 11, cbFall.y + 3}, 2.0f, (Color){160,255,180,255});
    }
    DrawText(TextFormat("Leaf Fall: %s", settingLeafFallEnabled ? "ON" : "OFF"),
             (int)cbFall.x + 22, (int)cbFall.y - 1, 11, (Color){190,220,235,220});

    Rectangle cbEarly = leaf_early_ramp_checkbox_rect();
    bool cbEarlyHover = CheckCollisionPointRec(mouse, (Rectangle){ cbEarly.x - 4, cbEarly.y - 4, cbEarly.width + 8, cbEarly.height + 8 });
    DrawRectangleRounded(cbEarly, 0.22f, 3, (Color){35, 42, 54, 240});
    DrawRectangleRoundedLinesEx(cbEarly, 0.22f, 3, 1.0f, cbEarlyHover ? (Color){180,220,250,220} : (Color){110,140,170,190});
    if (settingLeafEarlyCountRamp) {
        DrawLineEx((Vector2){cbEarly.x + 3, cbEarly.y + 8}, (Vector2){cbEarly.x + 6, cbEarly.y + 11}, 2.0f, (Color){160,255,180,255});
        DrawLineEx((Vector2){cbEarly.x + 6, cbEarly.y + 11}, (Vector2){cbEarly.x + 11, cbEarly.y + 3}, 2.0f, (Color){160,255,180,255});
    }
    DrawText(TextFormat("Leaf Early Ramp: %s", settingLeafEarlyCountRamp ? "ON" : "OFF"),
             (int)cbEarly.x + 22, (int)cbEarly.y - 1, 11, (Color){190,220,235,220});

    int ly2 = (int)(pr.y + pr.height - 30);
    DrawCircle((int)pr.x + PANEL_PAD + 5, ly2 + 5, 4, (Color){80, 180, 100, 220});
    const char *footerTxt = (maxScroll > 0.0f)
        ? "= sliders are live | wheel on panel to scroll"
        : "= all sliders are live (no auto regen)";
    DrawText(footerTxt, (int)pr.x + PANEL_PAD + 14, ly2 - 1, 10, (Color){140,160,180,200});
}

static void draw_hud(float fps) {
    DrawRectangle(8, 6, 370, 160, (Color){0,0,0,140});
    int y = 10;
    DrawText("Plant Growth Simulator", 14, y, 18, WHITE);  y += 24;
    DrawText(TextFormat("FPS: %.0f", fps), 14, y, 16, LIME);          y += 20;
    DrawText(TextFormat("Growth: %.1f%%", growthAge*100), 14, y, 16, WHITE); y += 20;
    DrawText(TextFormat("Seed: %d  Seg: %d  Leaf: %d", plantSeed, segmentCount, leafCount), 14, y, 16, WHITE); y += 22;
    DrawText("SPACE=grow  R=regen  W=wire  P=user-snapshot  1-5=presets", 14, y, 14, GRAY);
    // Draw slider panel
    draw_slider_panel();
}

// ─── Main ───────────────────────────────────────────────────────────────────

static inline float current_fps(float dt) {
    return 1.0f / fmaxf(dt, 0.0001f);
}

static void regenerate_with_current_seed(float elapsed) {
    growthAge = 0.0f;
    autoGrow = true;
    generate_plant();
    logElapsedAtGen = elapsed;
    perf_reset();
}

static void regenerate_with_random_seed(float elapsed) {
    plantSeed = GetRandomValue(1, 99999);
    regenerate_with_current_seed(elapsed);
}

static void start_auto_preset_snapshot_run(int presetIdx, int seedBase, float elapsed) {
    if (presetIdx < 0 || presetIdx >= presetCount) return;
    apply_preset(presetIdx);
    plantSeed = seedBase + presetIdx;
    regenerate_with_current_seed(elapsed);
    printf("[AUTO] preset %d/%d: %s  seed=%d\n",
           presetIdx + 1, presetCount, presets[presetIdx].name, plantSeed);
}

int main(void) {
    SetConfigFlags(FLAG_MSAA_4X_HINT | FLAG_WINDOW_RESIZABLE);
    InitWindow(1280, 800, "SpeedTree-Style Plant Simulator");
    SetTargetFPS(60);

    Camera3D camera = {0};
    camera.up = (Vector3){0,1,0};
    camera.fovy = 43.0f;
    camera.projection = CAMERA_PERSPECTIVE;

    generate_plant();
    init_gpu_leaves();
    init_gpu_segments();
    init_shaders();
    // Assign custom shaders to GPU materials
    gpuSegMat.shader  = branchShader;
    gpuLeafMat.shader = leafShader;
    logElapsedAtGen = 0.0f;
    perf_reset();
    float elapsed = 0;

    const char *autoPresetEnv = getenv("PLANT_AUTO_PRESET_SNAPSHOTS");
    bool autoPresetSweep = (autoPresetEnv && autoPresetEnv[0] && strcmp(autoPresetEnv, "0") != 0);
    int autoPresetIdx = 0;
    bool autoPresetSnapSaved = false;
    float autoPresetNextActionAt = 0.0f;
    const int autoPresetSeedBase = 91000;
    if (autoPresetSweep) {
        start_auto_preset_snapshot_run(autoPresetIdx, autoPresetSeedBase, elapsed);
    }

    while (!WindowShouldClose()) {
        float dt = GetFrameTime();
        elapsed += dt;

        // Input
        if (IsKeyPressed(KEY_SPACE)) { autoGrow = !autoGrow; if (growthAge >= 1) { growthAge = 0; autoGrow = true; } }
        if (IsKeyPressed(KEY_R))     regenerate_with_random_seed(elapsed);
        if (IsKeyPressed(KEY_W))     wireframeMode = !wireframeMode;
        if (IsKeyPressed(KEY_P))     save_manual_snapshot(elapsed, current_fps(dt));

        // Presets: keys 1-5
        for (int pi = 0; pi < presetCount; pi++) {
            if (IsKeyPressed(KEY_ONE + pi)) {
                apply_preset(pi);
                regenerate_with_random_seed(elapsed);
                break;
            }
        }

        if (autoPresetSweep) {
            if (!autoGrow && growthAge >= 0.999f && !autoPresetSnapSaved) {
                save_auto_snapshot(elapsed, current_fps(dt));
                autoPresetSnapSaved = true;
                autoPresetNextActionAt = elapsed + 0.45f;
            } else if (autoPresetSnapSaved && elapsed >= autoPresetNextActionAt) {
                autoPresetIdx++;
                if (autoPresetIdx >= presetCount) {
                    printf("[AUTO] preset snapshot sweep complete.\n");
                    break;
                }
                start_auto_preset_snapshot_run(autoPresetIdx, autoPresetSeedBase, elapsed);
                autoPresetSnapSaved = false;
            }
        }

        // Slider UI
        if (!autoPresetSweep) {
            update_sliders();
        } else {
            activeSlider = -1;
            sliderHovered = false;
        }

        // Camera — only orbit when NOT interacting with sliders
        bool canOrbitCamera = (activeSlider < 0 && !sliderHovered);
        if (canOrbitCamera && (IsMouseButtonDown(MOUSE_BUTTON_LEFT) || IsMouseButtonDown(MOUSE_BUTTON_RIGHT))) {
            Vector2 d = GetMouseDelta();
            camYaw   -= d.x * 0.005f;
            camPitch  = clampf(camPitch - d.y*0.005f, 0.05f, 1.45f);
        }
        float wh = GetMouseWheelMove();
        if (wh != 0 && !sliderHovered) camDist = clampf(camDist - wh*1.2f, 3.0f, 80.0f);
        camera.position = (Vector3){
            camTarget.x + camDist*cosf(camPitch)*sinf(camYaw),
            camTarget.y + camDist*sinf(camPitch),
            camTarget.z + camDist*cosf(camPitch)*cosf(camYaw),
        };
        camera.target = camTarget;

        // Growth
        if (autoGrow) {
            float prevAge = growthAge;
            growthAge = clampf(growthAge + dt*growthSpeed, 0, 1);
            // Log growth snapshots at regular intervals
            if (growthAge >= logNextThreshold) {
                float curFps = current_fps(dt);
                log_growth_snapshot(elapsed, curFps);
                logNextThreshold = growthAge + LOG_SNAPSHOT_INTERVAL;
            }
            if (growthAge >= 1.0f && prevAge < 1.0f) {
                log_final_summary(elapsed, current_fps(dt));
                autoGrow = false;
            }
        }
        // Detect slider parameter changes
        log_check_slider_changes();

        // Simulate
        update_cached_density();
        update_frustum();
        update_wind_grid(elapsed);
        double t0 = get_time_sec();
        update_segments(elapsed, dt);
        double t1 = get_time_sec();
        update_leaves(elapsed, dt);
        double t2 = get_time_sec();
        perf.updateSegTime  = t1 - t0;
        perf.updateLeafTime = t2 - t1;

        // Update shader uniforms (sun position, camera)
        update_shader_uniforms(elapsed);

        // Render
        BeginDrawing();
        ClearBackground(BLACK);
        // Sky gradient (drawn in 2D, 3D scene draws over it)
        draw_sky_gradient();
        BeginMode3D(camera);
        draw_ground();
        double t3 = get_time_sec();
        if (wireframeMode) rlEnableWireMode();
        build_and_draw_segment_batch();
        double t4 = get_time_sec();
        perf.renderSegTime = t4 - t3;
        build_and_draw_leaf_batch();
        if (wireframeMode) rlDisableWireMode();
        double t5 = get_time_sec();
        perf.renderLeafTime = t5 - t4;
        perf.totalFrameTime = (double)dt;
        float curFpsVal = current_fps(dt);
        perf_record_fps(curFpsVal);
        perf_accumulate();
        EndMode3D();
        draw_hud(curFpsVal);
        EndDrawing();
    }
    cleanup_shaders();
    cleanup_gpu_leaves();
    cleanup_gpu_segments();
    // Write final log if not yet done (user closed window before 100%)
    if (!logFinalWritten && logFile) {
        fprintf(logFile, "\n[SESSION END]  Growth reached %.1f%% — window closed before maturity\n", growthAge*100.0f);
        log_growth_snapshot(elapsed, 0);
    }
    log_close();
    CloseWindow();
    return 0;
}
