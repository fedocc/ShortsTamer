set -eu
for n in gain rr metrics; do
 if [ "$n" = metrics ];then arg='\input{metrics.tex}';else arg="\def\formula{\\$n}\input{metrics.tex}";fi
 latex -no-shell-escape -interaction=nonstopmode -halt-on-error -jobname="$n" "$arg" > "$n-build.log" || { tail -12 "$n-build.log"; exit 1; }
 dvisvgm --no-fonts --exact -b min -o "$n.svg" "$n.dvi" 2> "$n-svg.log"
done
