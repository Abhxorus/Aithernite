# Huella del núcleo SNN

`golden.cpp` calcula una huella determinista del núcleo (`Network`, `Agent`, formatos DRHN) y
`golden_orig.txt` es la referencia original. Si la salida coincide, el núcleo no cambió.

```bash
g++ -O2 -std=c++20 -I include tools/snn_huella/golden.cpp src/*.cpp -o golden -pthread
./golden . > huella.txt
diff tools/snn_huella/golden_orig.txt huella.txt && echo HUELLA_OK
```

En Windows (Developer Command Prompt de Visual Studio):

```bat
cl /O2 /std:c++20 /EHsc /I include tools\snn_huella\golden.cpp src\*.cpp /Fe:golden.exe
golden.exe . > huella.txt
fc tools\snn_huella\golden_orig.txt huella.txt
```

Verificada en la congelación del laboratorio SNN (noviembre de 2026): HUELLA_OK.
