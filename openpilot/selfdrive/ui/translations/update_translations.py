#!/usr/bin/env python3
from itertools import chain
import os
from openpilot.common.basedir import BASEDIR
from openpilot.system.ui.lib.multilang import SYSTEM_UI_DIR, UI_DIR, TRANSLATIONS_DIR, multilang
from openpilot.selfdrive.ui.translations.potools import extract_alert_strings, extract_json_strings, extract_strings, generate_pot, \
                                                         init_po, merge_entries, merge_po

LANGUAGES_FILE = os.path.join(str(TRANSLATIONS_DIR), "languages.json")
POT_FILE = os.path.join(str(TRANSLATIONS_DIR), "app.pot")

# The alerts are written in English by the processes that make them; the UI translates what it is sent,
# see selfdrive/ui/sunnypilot/onroad/alert_text.py.
ALERT_FILES = [
  "openpilot/selfdrive/selfdrived/events.py",
  "openpilot/sunnypilot/selfdrive/selfdrived/events.py",
  "openpilot/sunnypilot/selfdrive/selfdrived/events_base.py",
]
OFFROAD_ALERTS_FILE = "openpilot/selfdrive/selfdrived/alerts_offroad.json"
# of the UI of the small screen, which is not translated: what the large screen takes its Firehose status from
MICI_FILES = ["openpilot/selfdrive/ui/mici/layouts/settings/firehose.py"]


def walk_sunnypilot_ui():
  for root, dirnames, filenames in os.walk(os.path.join(str(UI_DIR), "sunnypilot")):
    # the mici UI is not translated, neither here nor in selfdrive/ui/mici
    dirnames[:] = [d for d in dirnames if d not in ("mici", "tests")]
    yield root, dirnames, filenames


def update_translations():
  files = []
  for root, _, filenames in chain(os.walk(SYSTEM_UI_DIR),
                                  os.walk(os.path.join(str(UI_DIR), "widgets")),
                                  os.walk(os.path.join(str(UI_DIR), "layouts")),
                                  os.walk(os.path.join(str(UI_DIR), "onroad")),
                                  walk_sunnypilot_ui()):
    for filename in filenames:
      if filename.endswith(".py"):
        files.append(os.path.relpath(os.path.join(root, filename), BASEDIR))

  # Extract translatable strings and generate .pot template
  entries = merge_entries(extract_strings(files + MICI_FILES, BASEDIR),
                          extract_alert_strings(ALERT_FILES, BASEDIR),
                          extract_json_strings(OFFROAD_ALERTS_FILE, BASEDIR, "text"))
  generate_pot(entries, POT_FILE)

  # Generate/update translation files for each language
  for name in multilang.languages.values():
    po_file = os.path.join(str(TRANSLATIONS_DIR), f"app_{name}.po")
    if os.path.exists(po_file):
      merge_po(po_file, POT_FILE)
    else:
      init_po(POT_FILE, po_file, name)


if __name__ == "__main__":
  update_translations()
