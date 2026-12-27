//> using scala 3.7.2
//> using dep org.apache.commons:commons-math3:3.6.1
// Independent check of the corrected calendar-only bike task.
import scala.io.Source
import scala.util.Using
import org.apache.commons.math3.linear.*

@main def bike(): Unit =
  val lines = Using.resource(Source.fromFile("data/prepared/bike.csv"))(_.getLines.toVector)
  val header = lines.head.split(",")
  val target = "Rented Bike Count"
  require(header.count(_ == target) == 1 && header.contains("Hour"), "Expected one rental target and an Hour column")
  val idx = header.indexOf(target)
  val features = header.indices.filter(_ != idx)
  val rows = lines.tail.map(_.split(",").map(_.toDouble))
  require(rows.size == 8760 && rows.forall(_.length == header.length), "Expected 8760 complete hourly records")
  val (train, test) = rows.splitAt(rows.size - 73*24)
  val mu = features.map(j => train.map(_(j)).sum / train.size)
  val sd = features.zip(mu).map((j, m) => math.sqrt(train.map(r => math.pow(r(j)-m, 2)).sum / train.size))
  def design(r: Array[Double]) =
    Array(1.0) ++ features.indices.map(k => (r(features(k))-mu(k))/sd(k))
  val x = train.map(design).toArray
  val y = train.map(_(idx)).toArray
  val truth = test.map(_(idx))
  val avg = truth.sum/truth.size
  val sst = truth.map(t => math.pow(t-avg, 2)).sum
  println("model,target,n,rmse,r2")
  for name <- Seq("linear", "ridge") do
    // Add identity rows only for slopes, leaving the intercept unpenalized.
    val extra = if name == "ridge" then features.size else 0
    val penalty = Array.tabulate(extra, features.size+1)((i,j) => if i+1 == j then 1.0 else 0.0)
    val qr = new QRDecomposition(new Array2DRowRealMatrix(x ++ penalty))
    val w = qr.getSolver.solve(new ArrayRealVector(y ++ Array.fill(extra)(0.0)))
    val sse = test.map(r => math.pow(w.dotProduct(new ArrayRealVector(design(r)))-r(idx), 2)).sum
    println(s"$name,$target,${test.size},${math.sqrt(sse/test.size)},${1-sse/sst}")
