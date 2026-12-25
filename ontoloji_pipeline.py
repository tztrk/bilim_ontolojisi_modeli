# ontoloji_pipeline.py - Pipeline adımlarını sırayla çalıştıran ana betik.

import shutil
import subprocess
import sys
import time
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import List, Tuple, Optional

from config import FILE_PATHS, LOGGING_CONFIG
from utils import logger


class PipelineRunner:
    """Ontoloji oluşturma adımlarını sırayla çalıştıran ana sınıf."""

    EXTRACTOR_SCRIPTS = {
        "structured": "konu_cikarimi.py",
    }

    ONTOLOGY_SNAPSHOTS = {
        3: "ontoloji_iliskileri_adim4.json",
        4: "ontoloji_iliskileri_adim5.json",
    }
    ONTOLOGY_RESTORE_FOR_START = {4: 3, 5: 4, 6: 4}

    def __init__(self, extractor: str = "structured"):
        """Konu çıkarımı yöntemini ve adım listesini hazırlar."""
        self.output_dir = None
        self.steps = []
        self.completed_steps = []
        self.failed_steps = []

        if extractor not in self.EXTRACTOR_SCRIPTS:
            logger.warning(
                f"Unknown extractor '{extractor}'; falling back to 'structured'."
            )
            extractor = "structured"
        self.extractor = extractor

        self.install_mapping = {
            'sklearn': 'scikit-learn'
        }

    def create_output_directory(self) -> Path:
        """Koşu için zaman damgalı çıktı klasörü oluşturur."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = Path("outputs") / f"run_{timestamp}"
        output_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Created output directory: {output_dir}")
        return output_dir

    def setup_file_paths(self, output_dir: Path):
        """Dosya yollarını çıktı klasörüne göre ayarlar ve adım listesini oluşturur."""
        os.environ['OUTPUT_DIR'] = str(output_dir)
        os.environ['EXTRACTOR'] = self.extractor

        import importlib
        import config
        importlib.reload(config)
        from config import FILE_PATHS

        extractor_script = self.EXTRACTOR_SCRIPTS[self.extractor]

        self.steps = [
            (f"Extract topics from articles ({self.extractor})", extractor_script, FILE_PATHS['article_topics']),
            ("Extract unique labels", "konu_basligi_tekillestirme.py", FILE_PATHS['unique_labels']),
            ("Integrate data sources", "veri_birlestirme.py", FILE_PATHS['final_dataset']),
            ("Extract relationships", "iliski_cikarimi.py", FILE_PATHS['ontology_data']),
            ("Extract upper concept hierarchy (Yol B)", "ust_konu_iliskilendirme.py", FILE_PATHS['upper_concept_manifest']),
            ("Derive upper concepts for orphan associative clusters", "hiyerarsi_disi_ust_konular.py", FILE_PATHS['derived_relationships']),
            ("Merge derived broader relations (cycle-aware)", "iliski_birlestirme.py", FILE_PATHS['ontology_data_merged']),
            ("Create ontology schema", "owl_sema_olustur.py", FILE_PATHS['schema_file']),
            ("Populate ontology", "owl_sema_doldur.py", FILE_PATHS['output_ontology'])
        ]

        logger.info(f"File paths configured. Output directory: {output_dir}")
        logger.info(f"Topic extractor: {self.extractor} -> {extractor_script}")
        logger.debug(f"Expected output paths: {[step[2] for step in self.steps]}")

    def check_dependencies(self) -> Tuple[bool, List[str]]:
        """Gerekli Python paketlerinin kurulu olup olmadığını kontrol eder."""
        package_checks = {
            'pandas': 'pandas',
            'openai': 'openai', 
            'tqdm': 'tqdm',
            'requests': 'requests',
            'sentence_transformers': 'sentence_transformers',
            'sklearn': 'sklearn',
            'hdbscan': 'hdbscan',
            'rdflib': 'rdflib',
            'numpy': 'numpy',
            'torch': 'torch'
        }

        missing_packages = []

        for pip_name, import_name in package_checks.items():
            try:
                __import__(import_name)
            except ImportError:
                missing_packages.append(pip_name)

        return len(missing_packages) == 0, missing_packages

    def install_dependencies(self, packages: List[str]) -> bool:
        """Eksik paketleri pip ile kurar."""
        try:
            install_packages = [self.install_mapping.get(pkg, pkg) for pkg in packages]
            logger.info(f"Installing missing packages: {' '.join(install_packages)}")
            if install_packages != packages:
                logger.info(f"Package mapping applied: {dict(zip(packages, install_packages))}")

            pip_commands = [
                ["pip", "install"] + install_packages,
                [sys.executable, "-m", "pip", "install"] + install_packages,
                ["python", "-m", "pip", "install"] + install_packages,
                ["python3", "-m", "pip", "install"] + install_packages
            ]

            success = False
            last_error = None

            for cmd in pip_commands:
                try:
                    logger.info(f"Trying: {' '.join(cmd)}")
                    result = subprocess.run(
                        cmd,
                        capture_output=True,
                        text=True,
                        check=True
                    )

                    logger.info("Packages installed successfully!")
                    if result.stdout:
                        logger.info(f"Installation output: {result.stdout}")
                    success = True
                    break

                except subprocess.CalledProcessError as e:
                    last_error = e
                    logger.warning(f"Command failed: {' '.join(cmd)}")
                    continue
                except FileNotFoundError:
                    logger.warning(f"Command not found: {cmd[0]}")
                    continue

            if not success:
                logger.error(f"All pip installation methods failed. Last error: {last_error}")
                if last_error and last_error.stderr:
                    logger.error(f"Error output: {last_error.stderr}")
                return False

            deps_ok, still_missing = self.check_dependencies()
            if not deps_ok:
                logger.warning(f"Some packages may not have installed correctly: {still_missing}")
                return False

            return True

        except Exception as e:
            logger.error(f"Unexpected error during installation: {e}")
            return False

    def check_input_files(self) -> Tuple[bool, List[str]]:
        """Gerekli girdi dosyalarının var olup olmadığını kontrol eder."""
        required_files = [
            FILE_PATHS['input_csv'],
            'apikey.py'
        ]

        missing_files = []

        for file_path in required_files:
            if not Path(file_path).exists():
                missing_files.append(file_path)

        return len(missing_files) == 0, missing_files

    def run_step(self, script_name: str, expected_output: str) -> bool:
        """Tek bir adımı çalıştırır ve beklenen çıktının oluştuğunu kontrol eder."""
        try:
            logger.info(f"Running {script_name}...")
            logger.debug(f"Expected output path: {expected_output}")

            result = subprocess.run(
                [sys.executable, script_name],
                text=True,
                check=True,
                env=os.environ.copy()
            )

            expected_path = Path(expected_output).resolve()
            if expected_path.exists():
                logger.info(f"Step completed successfully. Output: {expected_path}")
                return True
            else:
                relative_path = Path(expected_output)
                if relative_path.exists():
                    logger.info(f"Step completed successfully. Output: {relative_path}")
                    return True
                else:
                    logger.error(f"Expected output not found: {expected_output}")
                    logger.error(f"Checked absolute path: {expected_path}")
                    logger.error(f"Checked relative path: {relative_path}")
                    logger.error(f"Current working directory: {Path.cwd()}")
                    if self.output_dir and self.output_dir.exists():
                        logger.error(f"Files in output directory {self.output_dir}:")
                        for f in self.output_dir.iterdir():
                            logger.error(f"  - {f.name}")
                    return False

        except subprocess.CalledProcessError as e:
            logger.error(f"Script failed with return code {e.returncode}")
            if hasattr(e, 'stderr') and e.stderr:
                logger.error(f"Error output: {e.stderr}")
            return False
        except Exception as e:
            logger.error(f"Unexpected error: {e}")
            return False

    def _post_merge_hook(self) -> None:
        """Birleştirilmiş ilişki dosyasını ontoloji doldurma adımının okuduğu yola kopyalar."""
        from config import FILE_PATHS as fp_local
        merged_path = fp_local.get('ontology_data_merged')
        target_path = fp_local.get('ontology_data')
        if not merged_path or not target_path:
            logger.warning("post-merge hook: FILE_PATHS eksik; kopyalama atlandı.")
            return
        if not Path(merged_path).exists():
            logger.warning(
                f"post-merge hook: merged dosya yok ({merged_path}); kopyalama atlandı."
            )
            return
        try:
            shutil.copy2(merged_path, target_path)
            logger.info(
                f"post-merge hook: {merged_path} -> {target_path} "
                "(owl_sema_doldur merged ontology_data okuyacak)"
            )
        except Exception as exc:
            logger.error(f"post-merge hook copy failed: {exc}")

    def _current_file_paths(self):
        """Güncel dosya yolu yapılandırmasını döndürür."""
        from config import FILE_PATHS as fp_local
        return fp_local

    def _snapshot_ontology_data(self, step_idx: int) -> None:
        """4. ve 5. adımların ilişki çıktısını yedekler."""
        name = self.ONTOLOGY_SNAPSHOTS.get(step_idx)
        if not name or self.output_dir is None:
            return
        src = self._current_file_paths().get("ontology_data")
        dst = self.output_dir / name
        if not src or not Path(src).exists():
            logger.warning(
                f"Ara çıktı yedeği atlandı (adım {step_idx + 1}): kaynak yok ({src})"
            )
            return
        try:
            shutil.copy2(src, dst)
            logger.info(f"Ara çıktı yedeklendi: {src} -> {dst}")
        except Exception as exc:
            logger.error(f"Ara çıktı yedeği alınamadı (adım {step_idx + 1}): {exc}")

    def _restore_ontology_data_for_resume(self, start_idx: int) -> None:
        """Ortadan devam ederken ilgili adımın temiz girdisini geri yükler."""
        snap_idx = self.ONTOLOGY_RESTORE_FOR_START.get(start_idx)
        if snap_idx is None or self.output_dir is None:
            return
        name = self.ONTOLOGY_SNAPSHOTS[snap_idx]
        src = self.output_dir / name
        dst = self._current_file_paths().get("ontology_data")
        if not dst:
            logger.warning("Ara çıktı geri yükleme atlandı: ontology_data yolu yok.")
            return
        if not src.exists():
            logger.warning(
                f"{src.name} bulunamadı; ontoloji_iliskileri.json olduğu gibi kullanılacak. "
                "Bu klasör yedek alınmadan önce üretilmiş olabilir."
            )
            return
        try:
            shutil.copy2(src, dst)
            logger.info(
                f"Ara çıktı geri yüklendi: {src.name} -> ontoloji_iliskileri.json "
                f"(adım {start_idx + 1} için temiz girdi)"
            )
        except Exception as exc:
            logger.error(f"Ara çıktı geri yüklenemedi: {exc}")

    def run_pipeline(self, start_from: Optional[int] = None, skip_steps: List[int] = None, auto_install: bool = False, existing_output_dir: Optional[str] = None):
        """Tüm adımları sırayla çalıştırır."""
        logger.info("="*50)
        logger.info("ONTOLOGY PIPELINE STARTED")
        logger.info("="*50)

        if existing_output_dir:
            self.output_dir = Path(existing_output_dir)
            if not self.output_dir.exists():
                logger.error(f"Belirtilen çıktı klasörü bulunamadı: {existing_output_dir}")
                return False
            logger.info(f"Mevcut klasör üzerinden devam ediliyor: {self.output_dir}")
        else:
            self.output_dir = self.create_output_directory()

        self.setup_file_paths(self.output_dir)

        deps_ok, missing_deps = self.check_dependencies()
        if not deps_ok:
            logger.error(f"Missing dependencies: {missing_deps}")

            if auto_install:
                logger.info("Auto-installing missing dependencies...")
                if not self.install_dependencies(missing_deps):
                    logger.error("Failed to install dependencies automatically")
                    return False
            else:
                response = input(f"\nInstall missing dependencies? (y/n): ")
                if response.lower() == 'y':
                    if not self.install_dependencies(missing_deps):
                        logger.error("Failed to install dependencies")
                        return False
                else:
                    logger.error("Cannot proceed without required dependencies")
                    logger.error("Install manually with: pip install " + " ".join(missing_deps))
                    return False

        files_ok, missing_files = self.check_input_files()
        if not files_ok:
            logger.error(f"Missing input files: {missing_files}")
            return False

        start_idx = start_from if start_from is not None else 0
        skip_indices = skip_steps if skip_steps is not None else []

        if start_from is not None:
            self._restore_ontology_data_for_resume(start_idx)

        total_steps = len(self.steps)
        start_time = time.time()

        for idx, (step_name, script_name, expected_output) in enumerate(self.steps[start_idx:], start_idx):
            if idx in skip_indices:
                logger.info(f"Skipping step {idx + 1}: {step_name}")
                continue

            logger.info(f"\nStep {idx + 1}/{total_steps}: {step_name}")
            logger.info("-" * 40)
            logger.debug(f"Expected output for this step: {expected_output}")

            step_start = time.time()
            success = self.run_step(script_name, expected_output)
            step_duration = time.time() - step_start

            if success:
                self.completed_steps.append((idx, step_name))
                logger.info(f"Step completed in {step_duration:.1f} seconds")
                if idx in self.ONTOLOGY_SNAPSHOTS:
                    self._snapshot_ontology_data(idx)
                if script_name == "iliski_birlestirme.py":
                    self._post_merge_hook()
            else:
                self.failed_steps.append((idx, step_name))
                logger.error(f"Step failed after {step_duration:.1f} seconds")

                response = input("\nContinue with next step? (y/n): ")
                if response.lower() != 'y':
                    break

        total_duration = time.time() - start_time
        self.print_summary(total_duration)

        return len(self.failed_steps) == 0

    def print_summary(self, duration: float):
        """Koşu özetini yazdırır."""
        logger.info("\n" + "="*50)
        logger.info("PIPELINE SUMMARY")
        logger.info("="*50)

        logger.info(f"Total duration: {duration:.1f} seconds ({duration/60:.1f} minutes)")
        logger.info(f"Completed steps: {len(self.completed_steps)}")
        logger.info(f"Failed steps: {len(self.failed_steps)}")

        if self.completed_steps:
            logger.info("\nCompleted:")
            for idx, name in self.completed_steps:
                logger.info(f"  ✓ Step {idx + 1}: {name}")

        if self.failed_steps:
            logger.info("\nFailed:")
            for idx, name in self.failed_steps:
                logger.info(f"  ✗ Step {idx + 1}: {name}")

        if len(self.failed_steps) == 0:
            logger.info("\n✅ Pipeline completed successfully!")
            if self.output_dir:
                logger.info(f"All outputs saved to: {self.output_dir}")
                logger.info(f"Final ontology output: {self.output_dir / FILE_PATHS['output_ontology']}")
            else:
                logger.info(f"Final ontology output: {FILE_PATHS['output_ontology']}")
        else:
            logger.info("\n❌ Pipeline completed with errors")
            if self.output_dir:
                logger.info(f"Partial outputs saved to: {self.output_dir}")


def main():
    """Komut satırı argümanlarını okur ve pipeline'ı başlatır."""
    import argparse

    parser = argparse.ArgumentParser(description="Run the ontology creation pipeline")
    parser.add_argument(
        "--start-from", 
        type=int, 
        help="Start from specific step (1-based index)"
    )
    parser.add_argument(
        "--skip", 
        type=int, 
        nargs="+", 
        help="Skip specific steps (1-based indices)"
    )
    parser.add_argument(
        "--check-only", 
        action="store_true", 
        help="Only check dependencies and files without running"
    )
    parser.add_argument(
        "--install-deps", 
        action="store_true", 
        help="Automatically install missing dependencies without asking"
    )
    parser.add_argument(
        "--provider",
        choices=["openai", "ollama"],
        help="Select provider for LLM calls (openai or ollama)"
    )
    parser.add_argument(
        "--ollama-model",
        help="Override Ollama model name (e.g., llama3.1)"
    )
    parser.add_argument(
        "--ollama-base-url",
        help="Override Ollama base URL (default http://localhost:11434)"
    )
    parser.add_argument(
        "--openai-model",
        help="Override OpenAI model name (e.g., gpt-4o)"
    )
    parser.add_argument(
        "--output-dir",
        help="Mevcut bir çıktı klasörü üzerinden devam etmek için (örn: outputs/run_20251221_022822)"
    )
    parser.add_argument(
        "--extractor",
        choices=["structured"],
        default="structured",
        help=(
            "Step 1 konu çıkarımı yöntemi: 'structured' (7 eksen + MMR + "
            "hierarchy_suggestions). Eski 'prmt3' yolu kaldırıldı."
        ),
    )

    args = parser.parse_args()

    extractor = (args.extractor or os.environ.get("EXTRACTOR") or "structured").lower()
    if extractor not in PipelineRunner.EXTRACTOR_SCRIPTS:
        extractor = "structured"
    os.environ["EXTRACTOR"] = extractor

    runner = PipelineRunner(extractor=extractor)

    provider = args.provider or os.environ.get("PROVIDER")
    if not provider:
        user_choice = input("Provider seçin (openai/ollama) [openai]: ").strip().lower()
        provider = user_choice if user_choice in ("openai", "ollama") else "openai"
    os.environ["PROVIDER"] = provider

    if args.ollama_model:
        os.environ["OLLAMA_MODEL"] = args.ollama_model
    if args.ollama_base_url:
        os.environ["OLLAMA_BASE_URL"] = args.ollama_base_url
    if args.openai_model:
        os.environ["OPENAI_MODEL"] = args.openai_model

    from config import API_CONFIG
    if provider == "ollama":
        if "OLLAMA_MODEL" not in os.environ:
            os.environ["OLLAMA_MODEL"] = API_CONFIG.get('ollama_model', 'llama3.1')
        if "OLLAMA_BASE_URL" not in os.environ:
            os.environ["OLLAMA_BASE_URL"] = API_CONFIG.get('ollama_base_url', 'http://localhost:11434')

    if args.check_only:
        deps_ok, missing_deps = runner.check_dependencies()
        files_ok, missing_files = runner.check_input_files()

        print("\nDependency Check:")
        if deps_ok:
            print("  ✓ All dependencies installed")
        else:
            print(f"  ✗ Missing: {missing_deps}")

        print("\nFile Check:")
        if files_ok:
            print("  ✓ All input files present")
        else:
            print(f"  ✗ Missing: {missing_files}")

        sys.exit(0 if deps_ok and files_ok else 1)

    start_from = args.start_from - 1 if args.start_from else None
    skip_steps = [s - 1 for s in args.skip] if args.skip else None

    success = runner.run_pipeline(
        start_from=start_from, 
        skip_steps=skip_steps, 
        auto_install=args.install_deps,
        existing_output_dir=args.output_dir
    )
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
