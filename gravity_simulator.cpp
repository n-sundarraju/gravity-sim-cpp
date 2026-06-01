#include <GLFW/glfw3.h>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <vector>
#include <deque>
#include <string>
#include <sstream>

struct Vec3 {
    double x, y, z;

    Vec3() : x(0.0), y(0.0), z(0.0) {}
    Vec3(double x_, double y_, double z_) : x(x_), y(y_), z(z_) {}

    Vec3 operator+(const Vec3& o) const { return Vec3(x + o.x, y + o.y, z + o.z); }
    Vec3 operator-(const Vec3& o) const { return Vec3(x - o.x, y - o.y, z - o.z); }
    Vec3 operator*(double s) const { return Vec3(x * s, y * s, z * s); }
    Vec3 operator/(double s) const { return Vec3(x / s, y / s, z / s); }
    Vec3& operator+=(const Vec3& o) { x += o.x; y += o.y; z += o.z; return *this; }
    Vec3& operator-=(const Vec3& o) { x -= o.x; y -= o.y; z -= o.z; return *this; }
    Vec3& operator*=(double s) { x *= s; y *= s; z *= s; return *this; }
};

static Vec3 operator*(double s, const Vec3& v) { return v * s; }

static double dot(const Vec3& a, const Vec3& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

static double length(const Vec3& v) {
    return std::sqrt(dot(v, v));
}

static Vec3 normalize(const Vec3& v) {
    double len = length(v);
    if (len < 1e-12) return Vec3();
    return v / len;
}

static Vec3 cross(const Vec3& a, const Vec3& b) {
    return Vec3(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    );
}

struct Body {
    Vec3 position;
    Vec3 velocity;
    Vec3 color;
    double mass;
    double radius;
    std::deque<Vec3> trail;
};

struct Camera {
    double yaw = 0.6;
    double pitch = 0.35;
    double distance = 32.0;
    Vec3 target = Vec3(0.0, 0.0, 0.0);
};

static const double G = 18.0;
static const double SOFTENING = 0.12;
static const double FIXED_DT = 1.0 / 240.0;
static const std::size_t TRAIL_LENGTH = 220;

static bool paused = false;
static bool drawTrails = true;
static bool drawAxes = true;
static bool wireframeBodies = false;
static int focusedBody = -1;
static Camera camera;
static std::vector<Body> bodies;

static void pushTrail(Body& body) {
    body.trail.push_back(body.position);
    if (body.trail.size() > TRAIL_LENGTH) {
        body.trail.pop_front();
    }
}

static std::vector<Vec3> computeAccelerations(const std::vector<Body>& state) {
    std::vector<Vec3> accel(state.size(), Vec3());
    for (std::size_t i = 0; i < state.size(); ++i) {
        for (std::size_t j = 0; j < state.size(); ++j) {
            if (i == j) continue;
            Vec3 r = state[j].position - state[i].position;
            double dist2 = dot(r, r) + SOFTENING * SOFTENING;
            double invDist = 1.0 / std::sqrt(dist2);
            double invDist3 = invDist * invDist * invDist;
            accel[i] += r * (G * state[j].mass * invDist3);
        }
    }
    return accel;
}

static void initializeSystem() {
    bodies.clear();

    Body star;
    star.position = Vec3(0.0, 0.0, 0.0);
    star.velocity = Vec3(0.0, 0.0, 0.0);
    star.mass = 1200.0;
    star.radius = 1.45;
    star.color = Vec3(1.0, 0.85, 0.2);
    bodies.push_back(star);

    auto circularSpeed = [&](double r) {
        return std::sqrt(G * star.mass / r);
    };

    Body p1;
    p1.position = Vec3(8.0, 0.0, 0.0);
    p1.velocity = Vec3(0.0, 0.0, circularSpeed(8.0) * 0.98);
    p1.mass = 1.8;
    p1.radius = 0.42;
    p1.color = Vec3(0.3, 0.7, 1.0);
    bodies.push_back(p1);

    Body p2;
    p2.position = Vec3(-13.0, 0.0, 0.0);
    p2.velocity = Vec3(0.0, 0.0, -circularSpeed(13.0) * 0.92);
    p2.mass = 3.2;
    p2.radius = 0.55;
    p2.color = Vec3(1.0, 0.45, 0.3);
    bodies.push_back(p2);

    Body p3;
    p3.position = Vec3(0.0, 5.0, -18.0);
    p3.velocity = Vec3(-circularSpeed(18.7) * 0.87, 0.0, 0.0);
    p3.mass = 2.4;
    p3.radius = 0.5;
    p3.color = Vec3(0.5, 1.0, 0.55);
    bodies.push_back(p3);

    Body p4;
    p4.position = Vec3(0.0, -7.0, 22.0);
    p4.velocity = Vec3(circularSpeed(23.1) * 0.8, 0.0, 0.0);
    p4.mass = 0.9;
    p4.radius = 0.33;
    p4.color = Vec3(0.9, 0.6, 1.0);
    bodies.push_back(p4);

    for (auto& b : bodies) {
        b.trail.clear();
        pushTrail(b);
    }
}

static void stepSimulation(double dt) {
    auto a0 = computeAccelerations(bodies);

    for (std::size_t i = 0; i < bodies.size(); ++i) {
        bodies[i].position += bodies[i].velocity * dt + a0[i] * (0.5 * dt * dt);
    }

    auto a1 = computeAccelerations(bodies);

    for (std::size_t i = 0; i < bodies.size(); ++i) {
        bodies[i].velocity += (a0[i] + a1[i]) * (0.5 * dt);
        pushTrail(bodies[i]);
    }
}

static void setPerspective(double fovYDeg, double aspect, double zNear, double zFar) {
    double f = 1.0 / std::tan(fovYDeg * 0.5 * M_PI / 180.0);
    double m[16] = {
        f / aspect, 0, 0, 0,
        0, f, 0, 0,
        0, 0, (zFar + zNear) / (zNear - zFar), -1,
        0, 0, (2 * zFar * zNear) / (zNear - zFar), 0
    };
    glMatrixMode(GL_PROJECTION);
    glLoadMatrixd(m);
}

static void lookAt(const Vec3& eye, const Vec3& center, const Vec3& up) {
    Vec3 f = normalize(center - eye);
    Vec3 s = normalize(cross(f, up));
    Vec3 u = cross(s, f);

    double m[16] = {
        s.x, u.x, -f.x, 0,
        s.y, u.y, -f.y, 0,
        s.z, u.z, -f.z, 0,
        -dot(s, eye), -dot(u, eye), dot(f, eye), 1
    };

    glMatrixMode(GL_MODELVIEW);
    glLoadMatrixd(m);
}

static Vec3 getCameraPosition() {
    double cp = std::cos(camera.pitch);
    return camera.target + Vec3(
        camera.distance * cp * std::cos(camera.yaw),
        camera.distance * std::sin(camera.pitch),
        camera.distance * cp * std::sin(camera.yaw)
    );
}

static void drawSphere(double radius, int slices, int stacks, bool wireframe) {
    for (int i = 0; i < stacks; ++i) {
        double lat0 = M_PI * (-0.5 + static_cast<double>(i) / stacks);
        double z0 = std::sin(lat0) * radius;
        double zr0 = std::cos(lat0) * radius;

        double lat1 = M_PI * (-0.5 + static_cast<double>(i + 1) / stacks);
        double z1 = std::sin(lat1) * radius;
        double zr1 = std::cos(lat1) * radius;

        GLenum mode = wireframe ? GL_LINE_STRIP : GL_QUAD_STRIP;
        glBegin(mode);
        for (int j = 0; j <= slices; ++j) {
            double lng = 2.0 * M_PI * static_cast<double>(j % (slices + 1)) / slices;
            double x = std::cos(lng);
            double y = std::sin(lng);

            glNormal3d(x * zr0 / radius, y * zr0 / radius, z0 / radius);
            glVertex3d(x * zr0, y * zr0, z0);

            glNormal3d(x * zr1 / radius, y * zr1 / radius, z1 / radius);
            glVertex3d(x * zr1, y * zr1, z1);
        }
        glEnd();
    }
}

static void drawAxesHelper(double len) {
    glDisable(GL_LIGHTING);
    glLineWidth(2.0f);
    glBegin(GL_LINES);
    glColor3f(1.0f, 0.2f, 0.2f);
    glVertex3f(0.0f, 0.0f, 0.0f);
    glVertex3f(static_cast<float>(len), 0.0f, 0.0f);

    glColor3f(0.2f, 1.0f, 0.2f);
    glVertex3f(0.0f, 0.0f, 0.0f);
    glVertex3f(0.0f, static_cast<float>(len), 0.0f);

    glColor3f(0.2f, 0.5f, 1.0f);
    glVertex3f(0.0f, 0.0f, 0.0f);
    glVertex3f(0.0f, 0.0f, static_cast<float>(len));
    glEnd();
    glEnable(GL_LIGHTING);
}

static void drawGrid(double size, int lines) {
    glDisable(GL_LIGHTING);
    glColor4f(0.35f, 0.38f, 0.42f, 0.45f);
    glLineWidth(1.0f);
    glBegin(GL_LINES);
    for (int i = -lines; i <= lines; ++i) {
        double p = size * i / lines;
        glVertex3d(p, 0.0, -size);
        glVertex3d(p, 0.0, size);
        glVertex3d(-size, 0.0, p);
        glVertex3d(size, 0.0, p);
    }
    glEnd();
    glEnable(GL_LIGHTING);
}

static void drawTrailsHelper() {
    if (!drawTrails) return;
    glDisable(GL_LIGHTING);
    glLineWidth(1.4f);
    for (const auto& body : bodies) {
        glBegin(GL_LINE_STRIP);
        for (std::size_t i = 0; i < body.trail.size(); ++i) {
            float alpha = static_cast<float>(i + 1) / static_cast<float>(body.trail.size());
            glColor4f(static_cast<float>(body.color.x), static_cast<float>(body.color.y), static_cast<float>(body.color.z), alpha * 0.85f);
            glVertex3d(body.trail[i].x, body.trail[i].y, body.trail[i].z);
        }
        glEnd();
    }
    glEnable(GL_LIGHTING);
}

static void drawBodiesHelper() {
    for (std::size_t i = 0; i < bodies.size(); ++i) {
        const auto& b = bodies[i];
        glPushMatrix();
        glTranslated(b.position.x, b.position.y, b.position.z);
        glColor3d(b.color.x, b.color.y, b.color.z);
        bool wire = wireframeBodies || (focusedBody == static_cast<int>(i));
        drawSphere(b.radius, 20, 16, wire);
        if (focusedBody == static_cast<int>(i)) {
            glDisable(GL_LIGHTING);
            glColor4f(1.0f, 1.0f, 1.0f, 0.5f);
            drawSphere(b.radius * 1.35, 16, 12, true);
            glEnable(GL_LIGHTING);
        }
        glPopMatrix();
    }
}

static void updateWindowTitle(GLFWwindow* window, double simTimeScale) {
    std::ostringstream oss;
    oss << "3D Gravity Simulator | "
        << (paused ? "Paused" : "Running")
        << " | dt=" << FIXED_DT
        << " | timeScale=" << simTimeScale
        << " | focus=" << (focusedBody < 0 ? std::string("barycenter") : std::to_string(focusedBody));
    glfwSetWindowTitle(window, oss.str().c_str());
}

static void processInput(GLFWwindow* window, double dt, double& timeScale) {
    const double rotSpeed = 1.4;
    const double zoomSpeed = 20.0;
    const double panSpeed = 10.0;

    if (glfwGetKey(window, GLFW_KEY_LEFT) == GLFW_PRESS) camera.yaw -= rotSpeed * dt;
    if (glfwGetKey(window, GLFW_KEY_RIGHT) == GLFW_PRESS) camera.yaw += rotSpeed * dt;
    if (glfwGetKey(window, GLFW_KEY_UP) == GLFW_PRESS) camera.pitch += rotSpeed * dt;
    if (glfwGetKey(window, GLFW_KEY_DOWN) == GLFW_PRESS) camera.pitch -= rotSpeed * dt;

    camera.pitch = std::fmax(-1.45, std::fmin(1.45, camera.pitch));

    if (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS) camera.distance -= zoomSpeed * dt;
    if (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS) camera.distance += zoomSpeed * dt;
    camera.distance = std::fmax(4.0, std::fmin(150.0, camera.distance));

    Vec3 eye = getCameraPosition();
    Vec3 forward = normalize(camera.target - eye);
    Vec3 right = normalize(cross(forward, Vec3(0.0, 1.0, 0.0)));
    Vec3 up = normalize(cross(right, forward));

    if (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS) camera.target -= right * (panSpeed * dt);
    if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS) camera.target += right * (panSpeed * dt);
    if (glfwGetKey(window, GLFW_KEY_Q) == GLFW_PRESS) camera.target -= up * (panSpeed * dt);
    if (glfwGetKey(window, GLFW_KEY_E) == GLFW_PRESS) camera.target += up * (panSpeed * dt);

    if (glfwGetKey(window, GLFW_KEY_EQUAL) == GLFW_PRESS || glfwGetKey(window, GLFW_KEY_KP_ADD) == GLFW_PRESS) {
        timeScale = std::fmin(8.0, timeScale + 0.75 * dt * 10.0);
    }
    if (glfwGetKey(window, GLFW_KEY_MINUS) == GLFW_PRESS || glfwGetKey(window, GLFW_KEY_KP_SUBTRACT) == GLFW_PRESS) {
        timeScale = std::fmax(0.1, timeScale - 0.75 * dt * 10.0);
    }
}

static void keyCallback(GLFWwindow* window, int key, int, int action, int) {
    if (action != GLFW_PRESS) return;

    switch (key) {
        case GLFW_KEY_ESCAPE:
            glfwSetWindowShouldClose(window, GLFW_TRUE);
            break;
        case GLFW_KEY_SPACE:
            paused = !paused;
            break;
        case GLFW_KEY_R:
            initializeSystem();
            break;
        case GLFW_KEY_T:
            drawTrails = !drawTrails;
            break;
        case GLFW_KEY_X:
            drawAxes = !drawAxes;
            break;
        case GLFW_KEY_F:
            wireframeBodies = !wireframeBodies;
            break;
        case GLFW_KEY_0:
            focusedBody = -1;
            break;
        case GLFW_KEY_1:
        case GLFW_KEY_2:
        case GLFW_KEY_3:
        case GLFW_KEY_4:
        case GLFW_KEY_5: {
            int idx = key - GLFW_KEY_1;
            if (idx >= 0 && idx < static_cast<int>(bodies.size())) focusedBody = idx;
            break;
        }
        default:
            break;
    }
}

int main() {
    if (!glfwInit()) {
        std::cerr << "Failed to initialize GLFW.\n";
        return 1;
    }

    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 2);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 1);

    GLFWwindow* window = glfwCreateWindow(1280, 800, "3D Gravity Simulator", nullptr, nullptr);
    if (!window) {
        std::cerr << "Failed to create GLFW window.\n";
        glfwTerminate();
        return 1;
    }

    glfwMakeContextCurrent(window);
    glfwSwapInterval(1);
    glfwSetKeyCallback(window, keyCallback);

    glEnable(GL_DEPTH_TEST);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    glEnable(GL_COLOR_MATERIAL);
    glEnable(GL_LIGHTING);
    glEnable(GL_LIGHT0);
    glEnable(GL_NORMALIZE);

    GLfloat lightPos[] = { 8.0f, 14.0f, 10.0f, 1.0f };
    GLfloat ambient[]  = { 0.12f, 0.12f, 0.14f, 1.0f };
    GLfloat diffuse[]  = { 0.95f, 0.95f, 0.95f, 1.0f };
    glLightfv(GL_LIGHT0, GL_POSITION, lightPos);
    glLightfv(GL_LIGHT0, GL_AMBIENT, ambient);
    glLightfv(GL_LIGHT0, GL_DIFFUSE, diffuse);

    initializeSystem();

    double accumulator = 0.0;
    double previousTime = glfwGetTime();
    double timeScale = 1.0;

    std::cout << "Controls:\n"
              << "Arrow keys: orbit camera\n"
              << "W/S: zoom\n"
              << "A/D: pan sideways\n"
              << "Q/E: pan vertically\n"
              << "+/-: change simulation speed\n"
              << "Space: pause/resume\n"
              << "R: reset system\n"
              << "T: toggle trails\n"
              << "X: toggle axes\n"
              << "F: toggle wireframe bodies\n"
              << "0-5: focus barycenter/body\n"
              << "Esc: quit\n";

    while (!glfwWindowShouldClose(window)) {
        double currentTime = glfwGetTime();
        double frameTime = currentTime - previousTime;
        previousTime = currentTime;
        if (frameTime > 0.1) frameTime = 0.1;

        processInput(window, frameTime, timeScale);

        if (focusedBody >= 0 && focusedBody < static_cast<int>(bodies.size())) {
            camera.target = bodies[focusedBody].position;
        } else {
            Vec3 barycenter;
            double totalMass = 0.0;
            for (const auto& b : bodies) {
                barycenter += b.position * b.mass;
                totalMass += b.mass;
            }
            if (totalMass > 1e-12) camera.target = barycenter / totalMass;
        }

        if (!paused) {
            accumulator += frameTime * timeScale;
            while (accumulator >= FIXED_DT) {
                stepSimulation(FIXED_DT);
                accumulator -= FIXED_DT;
            }
        }

        int width, height;
        glfwGetFramebufferSize(window, &width, &height);
        height = height == 0 ? 1 : height;
        glViewport(0, 0, width, height);

        glClearColor(0.035f, 0.04f, 0.06f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

        setPerspective(50.0, static_cast<double>(width) / static_cast<double>(height), 0.1, 500.0);
        Vec3 eye = getCameraPosition();
        lookAt(eye, camera.target, Vec3(0.0, 1.0, 0.0));

        drawGrid(35.0, 20);
        if (drawAxes) drawAxesHelper(5.0);
        drawTrailsHelper();
        drawBodiesHelper();

        updateWindowTitle(window, timeScale);
        glfwSwapBuffers(window);
        glfwPollEvents();
    }

    glfwDestroyWindow(window);
    glfwTerminate();
    return 0;
}
