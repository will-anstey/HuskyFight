#!/bin/zsh
# Builds the asset viewer and installs it as build/hf-view, together with the shaders that belong to it.
# The last one stays in place until the new one has passed its check.
set -euo pipefail
cd "${0:A:h}/.."
new=build/hf-view.new
flags=(-c release -j 6 --disable-index-store -debug-info-format none)
for try in 1 2 3 4; do
  rm -rf $new; mkdir -p $new; cp -R Shaders $new/Shaders
  swift build $flags --product hf-view 2>&1 | grep -E "error:|Compiling|Build" | tail -${LINES_SHOWN:-12}
  [[ ${pipestatus[1]} == 0 ]] || exit 1
  diff -rq Shaders $new/Shaders >/dev/null && break
  [[ $try == 4 ]] && { echo "The shaders keep changing. Try again when nobody edits them."; exit 1; }
done
ln -s ../../Assets $new/Assets
cp "$(swift build $flags --show-bin-path)/hf-view" $new/
HF_ROOT=$PWD/$new $new/hf-view --rehearse || { echo "The new viewer does not pass its check. The last one is still in place."; exit 1; }
rm -rf build/hf-view.d; mv $new build/hf-view.d
cat > build/hf-view <<'W'
#!/bin/zsh
# The asset viewer with its own copy of the shaders. Installed by scripts/build_view.sh.
here="${0:A:h}/hf-view.d"
HF_ROOT="$here" exec "$here/hf-view" "$@"
W
chmod +x build/hf-view
echo "installed build/hf-view"
