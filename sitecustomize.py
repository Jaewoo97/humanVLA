# # """Bootstrap path adjustments to access packages from the hrgym conda env."""  # HY
# # import glob  # HY
# # import importlib  # HY
# # import os  # HY
# # import sys  # HY
# #
# #
# # def _ensure_hrgym_site_packages():  # HY
# #     env_root = "/opt/conda/envs/hrgym"  # HY
# #     if not os.path.isdir(env_root):  # HY
# #         return  # HY
# #     pattern = os.path.join(env_root, "lib", "python*", "site-packages")  # HY
# #     for candidate in sorted(glob.glob(pattern)):  # HY
# #         if candidate not in sys.path and os.path.isdir(candidate):  # HY
# #             sys.path.append(candidate)  # HY
# #
# #
# # def _ensure_robosuite_available():  # HY
# #     try:  # HY
# #         importlib.import_module("robosuite")  # HY
# #         return  # HY
# #     except ModuleNotFoundError:  # HY
# #         pass  # HY
# #     _ensure_hrgym_site_packages()  # HY
# #     try:  # HY
# #         importlib.import_module("robosuite")  # HY
# #     except ModuleNotFoundError:  # HY
# #         msg = (
# #             "robosuite is not available. Please ensure the hrgym conda environment is "
# #             "installed and accessible."  # HY
# #         )  # HY
# #         raise ModuleNotFoundError(msg)  # HY
# #
# #
# # _ensure_robosuite_available()  # HY
# 
# """Bootstrap path adjustments to access packages from the hrgym conda env."""  # HY
# import glob  # HY
# import importlib  # HY
# import os  # HY
# import re  # HY
# import sys  # HY
# def _hrgym_site_packages():  # HY
#     env_root = "/opt/conda/envs/hrgym"  # HY
#     if not os.path.isdir(env_root):  # HY
#         return []  # HY
#     pattern = os.path.join(env_root, "lib", "python*", "site-packages")  # HY
#     candidates = []  # HY
#     for candidate in glob.glob(pattern):  # HY
#         if not os.path.isdir(candidate):  # HY
#             continue  # HY
#         version_root = os.path.basename(os.path.dirname(candidate))  # HY
#         match = re.match(r"python(\d+(?:\.\d+)*)", version_root)  # HY
#         if not match:  # HY
#             continue  # HY
#         version = tuple(int(part) for part in match.group(1).split("."))  # HY
#         candidates.append((version, candidate))  # HY
#     candidates.sort(reverse=True)  # HY
#     return [path for _, path in candidates]  # HY
# 
# 
# 
# def _ensure_robosuite_available():  # HY
#     try:  # HY
#         importlib.import_module("robosuite")  # HY
#         return  # HY
#     except ModuleNotFoundError:  # HY
#         pass  # HY
#     for candidate in _hrgym_site_packages():  # HY
#         if candidate not in sys.path:  # HY
#             sys.path.append(candidate)  # HY
#     importlib.import_module("robosuite")  # HY
# 
# 
# _ensure_robosuite_available()  # HY
# 

# """Ensure demos run with the hrgym interpreter."""  # HY
# import os  # HY
# import sys  # HY
# def _maybe_reexec_into_hrgym():  # HY
#     target = "/opt/conda/envs/hrgym/bin/python"  # HY
#     marker = "HRGYM_EXECUTED"  # HY
#     if os.environ.get(marker):  # HY
#         return  # HY
#     if not os.path.exists(target):  # HY
#         return  # HY
#     if os.path.realpath(sys.executable) == os.path.realpath(target):  # HY
#         return  # HY
#     os.environ[marker] = "1"  # HY
#     argv = getattr(sys, "argv", [target])  # HY
#     os.execv(target, [target] + list(argv))  # HY
# 
# 
# 
# _maybe_reexec_into_hrgym()  # HY

"""Ensure demos run with the hrgym interpreter."""  # HY
import os  # HY
import sys  # HY

def _maybe_reexec_into_hrgym():  # HY
    target = "/opt/conda/envs/hrgym/bin/python"  # HY
    marker = "HRGYM_EXECUTED"  # HY
    argv = list(getattr(sys, "argv", []))  # HY
    if os.environ.get(marker):  # HY
        return  # HY
    if not os.path.exists(target):  # HY
        return  # HY
    if os.path.realpath(sys.executable) == os.path.realpath(target):  # HY
        return  # HY
    if not argv:  # HY
        return  # HY
    raw = argv[0]  # HY
    if raw in {"-c", "-"}:  # HY
        return  # HY
    script = os.path.realpath(raw)  # HY
    if script.startswith("/opt/conda/bin/"):  # HY skip conda bootstrap tools
        return  # HY
    os.environ[marker] = "1"  # HY
    os.execv(target, [target, *argv])  # HY


_maybe_reexec_into_hrgym()  # HY
