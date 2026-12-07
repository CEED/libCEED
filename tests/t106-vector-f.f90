!-----------------------------------------------------------------------
      program test
      implicit none
      include 'ceed/fortran.h'

      integer ceed,err
      integer xsource,xborrow,xwrite,i,j,n
      integer borrowmemtype,writememtype
      real*8 a(10)
      real*8 b(10)
      real*8 c(10)
      real*8 diff
      integer*8 aoffset,boffset,coffset
      character arg*32

      call getarg(1,arg)

      call ceedinit(trim(arg)//char(0),ceed,err)

      n=10

      call ceedvectorcreate(ceed,n,xsource,err)

      do i=1,10
        a(i)=9+i
      enddo
      aoffset=0
      call ceedvectorsetarray(xsource,ceed_mem_host,ceed_use_pointer,a,aoffset,err)
      call ceedvectorsyncarray(xsource,ceed_mem_device,err)

      do i=1,2
        if (i == 1) then
          borrowmemtype = ceed_mem_host
          writememtype = ceed_mem_device
        else
          borrowmemtype = ceed_mem_device
          writememtype = ceed_mem_host
        endif

        call ceedvectorcreate(ceed,n,xborrow,err)
        call ceedvectorsetvalue(xborrow,0.0,err)
        call ceedvectorsyncarray(xborrow,ceed_mem_device,err)
        call ceedvectorcreate(ceed,n,xwrite,err)
        call ceedvectorsetvalue(xwrite,0.0,err)
        call ceedvectorsyncarray(xwrite,ceed_mem_device,err)

        call ceedvectorgetarray(xsource,borrowmemtype,b,boffset,err)
        call ceedvectorsetarray(xborrow,borrowmemtype,ceed_use_pointer,b,boffset,err)

        call ceedvectorgetarrayread(xborrow,writememtype,c,coffset,err)
        call ceedvectorsetarray(xwrite,writememtype,ceed_copy_values,c,coffset,err)
        call ceedvectorrestorearrayread(xborrow,c,coffset,err)
        
        call ceedvectorgetarrayread(xwrite,ceed_mem_host,c,coffset,err)
        do j=1,10
          diff = c(j+coffset)-(9+j)
          if (abs(diff)>1.0D-15) then
! LCOV_EXCL_START
            write(*,*) 'Error reading array c(',j,') = ',c(j+coffset),' != ',9+j
! LCOV_EXCL_STOP
          endif
        enddo
        call ceedvectorrestorearrayread(xwrite,c,coffset,err)

        call ceedvectortakearray(xborrow,borrowmemtype,b,boffset,err)
        call ceedvectorrestorearray(xsource,b,boffset,err)
        call ceedvectordestroy(xborrow,err)
        call ceedvectordestroy(xwrite,err)
      enddo

      call ceedvectordestroy(xsource,err)
      call ceeddestroy(ceed,err)

      end
!-----------------------------------------------------------------------
