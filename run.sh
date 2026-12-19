#!/bin/bash
set -eu
S=${SPARK_HOME:?Set SPARK_HOME}
mkdir -p target output
build=$(mktemp -d)
java -Dscala.usejavacp=true -cp "$S/jars/*" scala.tools.nsc.Main -d "$build" src/Lab4.scala
jar cf target/lab4.jar -C "$build" .
"$S/bin/spark-submit" --master 'local[4]' --driver-memory 3g --class Lab4 target/lab4.jar "$@"
