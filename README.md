# ApexSwarm

ApexSwarm coordina modelos locales mediante planificación paralela, generación de
candidatos, tests ejecutables, selección y revisión. Incluye un proxy compatible
con la API de OpenAI, una interfaz web y una app nativa para macOS.

Esta primera versión independiente procede del directorio de trabajo de
`next-lm_v1.0`. Su base Git es `26c1124`, con las fuentes de ApexSwarm presentes
en el workspace al preparar este repositorio. La versión del paquete es `0.1.0`.

## Instalación del proxy

Requiere Python 3.12 o posterior y un servidor local de inferencia compatible
con la API de OpenAI.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m inkling_lab.apex_server \
  --backend-url http://127.0.0.1:18888 \
  --backend-model thinkingmachines/Inkling-2-Mini \
  --backend-engine auto
```

En Windows se activa el entorno con `.venv\Scripts\Activate.ps1`.
También se puede iniciar el proxy con el comando `apexswarm`.

La interfaz web se sirve en `http://127.0.0.1:18940/` y la API en
`http://127.0.0.1:18940/v1`. El proxy publica tres modelos virtuales.

| Modelo | Uso |
| --- | --- |
| `apex-swarm-auto` | Enrutado adaptativo por turno |
| `apex-swarm-fast` | Ruta rápida |
| `apex-swarm-max` | Razonamiento paralelo profundo |

## Apple Silicon

El bootstrap descarga el runtime Splash y los modelos en Application Support.
Selecciona un perfil según la memoria disponible. Su ejecución requiere acceso
a Internet y espacio para los modelos. Los requisitos de macOS dependen de la
versión de Splash descargada.

```sh
zsh scripts/bootstrap_apexswarm.sh --check
zsh scripts/bootstrap_apexswarm.sh --install
zsh scripts/start_apexswarm_stack.sh
```

Para compilar la app nativa se necesitan las herramientas de desarrollo de Apple.

```sh
bash macos/ApexSwarmControlApp/build_app.sh
```

La app se genera en `output/apps/ApexSwarm Control.app`.
`scripts/build_installer_dmg.sh` prepara el instalador DMG.

El backend experimental MLX se instala con `python -m pip install -e ".[mlx]"`.
`APEX_ENGINE=hybrid` selecciona el stack Splash/Clover cuando ambos runtimes y
sus modelos están disponibles. La configuración también admite el proxy con
`--fast-backend-url` y `--fast-backend-model`.

## Windows

Los instaladores PowerShell descargan el motor Strata-Inkling y los modelos y
preparan la interfaz web como aplicación de escritorio.

```powershell
powershell -ExecutionPolicy Bypass -File .\windows\install_apexswarm_windows.ps1
```

Las opciones `-WithClover` y `-WithDFlash2` habilitan componentes adicionales.
El código fuente del instalador Inno Setup está en `windows/ApexSwarm.iss`.

## Clientes de programación

Con el proxy iniciado y el cliente correspondiente instalado, los lanzadores
configuran su conexión a ApexSwarm.

```sh
zsh scripts/launch_opencode_apexswarm.sh
zsh scripts/launch_pi_apexswarm.sh
zsh scripts/launch_omp_apexswarm.sh
```

`NEXTLM_APEX_URL` configura la URL del proxy para estos lanzadores.

## Pruebas

Las pruebas del proxy y de SwarmForge utilizan backends simulados. Las pruebas
visuales de SwarmForge ejecutan Chromium mediante Playwright.

```sh
python -m pip install -e ".[dev,visual]"
python -m playwright install chromium
python -m pytest tests/test_windows_port.py tests/test_swarm_forge_engine.py
```

La suite completa incluye componentes MLX y requiere Apple Silicon y el extra
`mlx`. Los tests del harness abren servidores HTTP locales.

```sh
python -m pip install -e ".[dev,mlx,visual]"
python -m pytest
```

## Código

- `scripts/apex_swarm.py` contiene planificación, ejecución y selección.
- `scripts/apex_sandbox.py` ejecuta los programas generados.
- `inkling_lab/apex_server.py` implementa el proxy y sirve la interfaz web.
- `inkling_lab/` contiene también el backend experimental MLX.
- `scripts/swarm_*.py` implementa generación de proyectos y verificación.
- `scripts/apex_swarm_eval.py` ejecuta las suites de evaluación incluidas.
- `macos/ApexSwarmControlApp/` contiene la app SwiftUI.
- `windows/` contiene los instaladores y lanzadores de Windows.
- `tests/` conserva las pruebas existentes de estos componentes.

## Licencia

Se conserva la licencia MIT y su aviso de copyright de `next-lm` en `LICENSE`.
Los motores y modelos descargados se distribuyen bajo sus propias licencias.
La copia de Three.js r160 conserva su licencia en `assets/webgl/three-r160/LICENSE`.
