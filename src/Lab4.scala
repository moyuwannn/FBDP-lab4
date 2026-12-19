import java.io.PrintWriter
import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.functions._
import org.apache.spark.ml.feature.VectorAssembler
import org.apache.spark.ml.classification.LogisticRegression
import org.apache.spark.ml.evaluation.BinaryClassificationEvaluator

object Lab4 {
  def save(name:String, lines:Iterator[String]):Unit = {
    val out = new PrintWriter("output/result"+name,"UTF-8")
    try lines.foreach(out.println) finally out.close()
  }
  def main(args:Array[String]):Unit = {
    val spark = SparkSession.builder.appName("Lab4-CustomerAnalysis").config("spark.sql.shuffle.partitions","8").getOrCreate()
    import spark.implicits._
    spark.sparkContext.setLogLevel("WARN")
    def read(name:String) = spark.read.option("header","true").csv(args(0)+"/customer_"+name+".csv")
    val p = read("profile")
    val f = read("finance")
    def keyed(df:org.apache.spark.sql.DataFrame) = df.rdd.map { row =>
      (row.getString(0),row.toSeq.tail.map(_.toString).toArray)
    }
    val merged = keyed(p).join(keyed(f),8).map { case (id,(a,b)) => id +: (a ++ b) }.cache()
    require(merged.count()==p.count() && merged.count()==f.count())
    save("1_1",merged.map(_.mkString("\t")).toLocalIterator)
    // Profile 0..9, AUM 10, total assets 11, debt 12, DR_CNT 18, CR_CNT 20
    val stats = merged.map { a =>
      val active = if(a(18).toDouble+a(20).toDouble>=1 && a(6).toInt>=2) 1 else 0
      (a(1),(1,BigDecimal(a(11)),BigDecimal(a(12)),a(4).toInt,active))
    }.reduceByKey((x,y)=>(x._1+y._1,x._2+y._2,x._3+y._3,x._4+y._4,x._5+y._5)).collect()
    save("1_2",stats.sortBy(_._1).iterator.map { case (org,(n,a,d,b,_)) =>
      s"$org\t$n,${a.setScale(2)},${d.setScale(2)},$b"
    })
    save("1_3",stats.sortBy {case (org,(n,_,_,_,k)) => (-k.toDouble/n,org)}.iterator.map {
      case (org,(n,_,_,_,k)) => f"$org%s\t$k%d\t$n%d\t${100.0*k/n}%.4f%%"
    })
    merged.unpersist()
    val all = p.join(f,Seq("CUST_ID")).withColumn("CUST_AUM",$"CUST_AUM".cast("decimal(22,2)")).cache()
    all.createOrReplaceTempView("customers")
    def query(id:String,sql:String):Unit = save(id,spark.sql(sql).collect().iterator.map(_.mkString("\t")))
    query("2_1","""select OPEN_ORG_NUM,n,round(m,2) from (select OPEN_ORG_NUM,count(*) n,avg(CUST_AUM) m from customers
      group by OPEN_ORG_NUM having count(*)>=100) order by m desc, OPEN_ORG_NUM limit 10""")
    query("2_2","""select IDF_TYP_CD,CUST_ID,CUST_AUM from
      (select *,row_number() over(partition by IDF_TYP_CD order by CUST_AUM desc,CUST_ID) as rn from customers)
      where rn<=3 order by IDF_TYP_CD,rn""")
    query("2_3","""with bands as (select *,case when int(CUST_PRODUCT_CNT)<=1 then '0-1'
      when int(CUST_PRODUCT_CNT)<=3 then '2-3' when int(CUST_PRODUCT_CNT)<=5 then '4-5'
      when int(CUST_PRODUCT_CNT)<=8 then '6-8' else '9-16' end as band from customers)
      select band,count(*),concat(round(100*avg(double(bad_good)),4),'%'),round(avg(CUST_AUM),2),
      concat(round(100*avg(case when double(CUST_ACCOUNT_OPEN_CNT)=0 then 0
      else double(CUST_ACCOUNT_LOST_CNT)/double(CUST_ACCOUNT_OPEN_CNT) end),4),'%')
      from bands group by band order by band""")

    val features = Array("CUST_ACCOUNT_CNT","CUST_PRODUCT_CNT","CUST_ACCOUNT_OPEN_CNT","CUST_ACCOUNT_LOST_CNT",
      "CUST_AUM","CUST_DEBT_AMT","CUST_SAVING_AMT","CUST_FINA_AMT","CUST_FOND_AMT","CUST_NADEBT_AMT",
      "DR_AMT","DR_CNT","CR_AMT","CR_CNT")
    val clean = features.foldLeft(all.withColumn("label",$"bad_good".cast("double"))) { (df,key) =>
      val v = col(key).cast("double")
      df.withColumn(key,signum(v)*log1p(abs(v)))
    }.na.drop(features :+ "label")
    val data = new VectorAssembler().setInputCols(features).setOutputCol("features").transform(clean)
      .select("CUST_ID","label","features").repartition(8,$"CUST_ID").sortWithinPartitions("CUST_ID").cache()
    val Array(train,test) = data.randomSplit(Array(0.7,0.3),20261219L)
    val pos = train.filter($"label"===1).count()
    val size = train.count()
    val weighted = train.withColumn("weight",when($"label"===1,lit((size-pos).toDouble/pos)).otherwise(1.0))
    val model = new LogisticRegression().setWeightCol("weight").setRegParam(0.01).setMaxIter(50).fit(weighted)
    val pred = model.transform(test).cache()
    save("3_1",pred.select($"CUST_ID",$"prediction".cast("int"),$"label".cast("int")).orderBy("CUST_ID")
      .rdd.map(_.mkString("\t")).toLocalIterator)
    println(s"TRAIN $size POS $pos TEST ${pred.count()}")
    pred.groupBy("prediction","label").count().show()
    for(metric <- Seq("areaUnderROC","areaUnderPR"))
      println(metric+" "+new BinaryClassificationEvaluator().setNumBins(0).setMetricName(metric).evaluate(pred))
    println("LAB4_DONE")
    Thread.sleep(args.lift(1).getOrElse("0").toLong)
    spark.stop()
  }
}

