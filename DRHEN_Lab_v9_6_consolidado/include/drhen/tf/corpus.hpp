// Corpus sintéticos para la batería secuencial (v8.2). Independiente del corpus congelado del laboratorio SNN.
//
//  - Gramática A: mismas listas de palabras que `nextchar` (sujeto verbo objeto [circunstancia]).
//    Se reservan 12 pares sujeto-verbo y 12 pares verbo-objeto que NUNCA aparecen en entrenamiento.
//  - kind Entreno / Misma: gramática A sin pares reservados (semillas distintas = corpus independientes).
//  - kind Composicional: gramática A donde cada frase contiene al menos un par reservado.
//  - kind Otra: gramática B, otras palabras y otro orden (circunstancia al inicio). Mide transferencia.
// Alfabeto: 27 símbolos (0 = espacio, 1..26 = a..z). `flag` marca los caracteres de verbo y objeto
// (en Composicional, solo los de la palabra que forma el par reservado) para medir acierto en esas posiciones.
#pragma once

#include "drhen/tf/tiny_gpt.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace drhen::tf {

enum class CorpusKind { Entreno, Misma, Composicional, Otra };

struct Corpus {
    std::vector<std::uint8_t> sym;
    std::vector<std::uint8_t> flag;
    std::string text() const {
        std::string s;
        for (auto c : sym) s += c == 0 ? ' ' : static_cast<char>('a' + c - 1);
        return s;
    }
};

namespace corpus_detail {
inline const std::array<const char*, 12> kSuj = {"el gato", "la nina", "mi padre", "el perro", "la maestra", "un amigo",
                                                 "el sol", "la luna", "mi hermana", "el viejo", "una vecina", "el cartero"};
inline const std::array<const char*, 12> kVer = {"come", "mira", "busca", "canta", "lleva", "abre",
                                                 "cuenta", "guarda", "pinta", "sigue", "toca", "deja"};
inline const std::array<const char*, 12> kObj = {"una flor", "el libro", "la mesa", "un barco", "la puerta", "el pan",
                                                 "una carta", "el rio", "la casa", "un arbol", "la sopa", "el jardin"};
inline const std::array<const char*, 8> kCir = {"en la tarde", "por la manana", "con calma", "sin prisa",
                                                "cerca del mar", "junto al fuego", "de noche", "otra vez"};
// Gramática B: vocabulario disjunto en lo posible.
inline const std::array<const char*, 10> kSujB = {"un zorro", "la reina", "tu primo", "el robot", "una abeja",
                                                  "el soldado", "la gaviota", "un monje", "la bruja", "el payaso"};
inline const std::array<const char*, 10> kVerB = {"salta", "rompe", "vende", "huele", "empuja",
                                                  "dibuja", "quema", "esconde", "lava", "escucha"};
inline const std::array<const char*, 10> kObjB = {"la valla", "un tambor", "el queso", "una nube", "el puente",
                                                  "la cometa", "un espejo", "el volcan", "la radio", "un tren"};
inline const std::array<const char*, 6> kCirB = {"ayer", "al amanecer", "sin miedo", "bajo la lluvia", "a veces", "en silencio"};

inline bool sv_reservado(std::uint32_t s, std::uint32_t v) { return v == (s * 5 + 3) % 12; }
inline bool vo_reservado(std::uint32_t v, std::uint32_t o) { return o == (v * 7 + 1) % 12; }

inline void put(Corpus& c, const char* w, std::uint8_t f) {
    for (const char* p = w; *p; ++p) {
        c.sym.push_back(*p == ' ' ? 0 : static_cast<std::uint8_t>(*p - 'a' + 1));
        c.flag.push_back(*p == ' ' ? 0 : f);
    }
}
inline void space(Corpus& c) { c.sym.push_back(0); c.flag.push_back(0); }
}  // namespace corpus_detail

inline Corpus make_corpus(CorpusKind kind, std::uint64_t seed, std::size_t length) {
    using namespace corpus_detail;
    Rng r(seed * 0x9E3779B97F4A7C15ULL + static_cast<std::uint64_t>(kind) * 1315423911ULL + 77);
    Corpus c;
    while (c.sym.size() < length) {
        if (kind == CorpusKind::Otra) {
            if (r.below(2)) { put(c, kCirB[r.below(6)], 0); space(c); }
            put(c, kSujB[r.below(10)], 0); space(c);
            put(c, kVerB[r.below(10)], 1); space(c);
            put(c, kObjB[r.below(10)], 1); space(c);
            continue;
        }
        std::uint32_t s = r.below(12), v = r.below(12), o = r.below(12);
        bool flag_v = true, flag_o = true;
        if (kind == CorpusKind::Composicional) {
            if (r.below(2)) {  // forzar par sujeto-verbo reservado
                v = (s * 5 + 3) % 12;
                flag_o = vo_reservado(v, o);
            } else {           // forzar par verbo-objeto reservado
                o = (v * 7 + 1) % 12;
                flag_v = sv_reservado(s, v);
            }
        } else {
            if (sv_reservado(s, v) || vo_reservado(v, o)) continue;  // entrenamiento y misma distribución: sin reservados
        }
        put(c, kSuj[s], 0); space(c);
        put(c, kVer[v], flag_v ? 1 : 0); space(c);
        put(c, kObj[o], flag_o ? 1 : 0);
        if (r.below(3) != 0) { space(c); put(c, kCir[r.below(8)], 0); }
        space(c);
    }
    c.sym.resize(length);
    c.flag.resize(length);
    return c;
}

}  // namespace drhen::tf
