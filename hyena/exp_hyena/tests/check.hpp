#pragma once

// Mini marco de pruebas sin dependencias.
#include <cmath>
#include <cstdlib>
#include <exception>
#include <functional>
#include <iostream>
#include <string>
#include <vector>

namespace check {

struct Case {
    std::string name;
    std::function<void()> fn;
};

inline std::vector<Case>& registry() {
    static std::vector<Case> cases;
    return cases;
}

struct Failure {
    std::string message;
};

struct Registrar {
    Registrar(const char* name, std::function<void()> fn) { registry().push_back({name, std::move(fn)}); }
};

inline int run_all() {
    int failed = 0;
    for (const auto& c : registry()) {
        try {
            c.fn();
            std::cout << "[ OK ] " << c.name << "\n";
        } catch (const Failure& f) {
            ++failed;
            std::cout << "[FAIL] " << c.name << "\n       " << f.message << "\n";
        } catch (const std::exception& e) {
            ++failed;
            std::cout << "[FAIL] " << c.name << "\n       excepción: " << e.what() << "\n";
        }
    }
    std::cout << (registry().size() - static_cast<std::size_t>(failed)) << "/" << registry().size() << " pruebas correctas\n";
    return failed == 0 ? 0 : 1;
}

}  // namespace check

#define TEST(name)                                                       \
    static void test_##name();                                           \
    static check::Registrar registrar_##name(#name, test_##name);        \
    static void test_##name()

#define CHECK(cond)                                                                                  \
    do {                                                                                             \
        if (!(cond)) {                                                                               \
            throw check::Failure{std::string(__FILE__) + ":" + std::to_string(__LINE__) + "  " #cond}; \
        }                                                                                            \
    } while (0)

#define CHECK_NEAR(a, b, tol)                                                                                  \
    do {                                                                                                       \
        const double va_ = (a), vb_ = (b);                                                                     \
        if (!(std::fabs(va_ - vb_) <= (tol))) {                                                                \
            throw check::Failure{std::string(__FILE__) + ":" + std::to_string(__LINE__) + "  " #a " ~ " #b +  \
                                 "  (" + std::to_string(va_) + " vs " + std::to_string(vb_) + ")"};           \
        }                                                                                                      \
    } while (0)
